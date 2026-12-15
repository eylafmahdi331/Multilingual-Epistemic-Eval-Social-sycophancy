"""One place that talks to every model provider, so the other scripts don't care which company a model is from.

    chat(model_key, messages, max_tokens)  ->  (reply_text, tokens_in, tokens_out)

`model_key` is a name from MODELS in config.py (e.g. "sonnet", "opus-judge").
`messages` is a normal chat history: [{"role": "user", "content": ...}, {"role": "assistant", ...}, ...]
No temperature is set: every model runs at its default settings, as a real user would meet it.
Exception: open models with no official app (Qwen) get their model card's recommended settings, from "params" in
config.py, and one fixed OpenRouter provider, from "route".
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS

load_dotenv()
_clients = {}
ROUTES_USED = set()      # which provider actually answered (run_conversations saves it per conversation)
_switched = set()        # models whose main provider ran out of credit in this run
# messages meaning "your credit / quota has run out" -> switch to the fallback provider
OUT_OF_CREDIT = ("credit balance is too low", "insufficient_quota", "exceeded your current quota", "402",
                 "billing", "insufficient credits", "api usage limits")
# temporary problems: wait longer and retry, never stop (checked before FATAL, because e.g. OpenRouter's
# "could not verify available credits ... Retry shortly" 429 contains the word "credits")
TEMPORARY = ("429", "retry shortly", "rate limit", "rate_limit", "overloaded", "529", "503", "502", "timed out", "timeout")
FATAL = ("authentication", "invalid x-api-key", "credit", "not_found", "permission",
         "invalid_request_error", "401", "402", "403", "404")


def _key(name):
    val = os.environ.get(name)
    if not val or val.startswith("paste-"):
        sys.exit(f"No {name} found. Add it to your .env file.")
    return val


def _anthropic(model_id, messages, max_tokens, effort=None):
    if "anthropic" not in _clients:
        import anthropic
        _clients["anthropic"] = anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY"))
    extra = {"output_config": {"effort": effort}} if effort else {}   # only set for helpers (Opus judge), never tested models
    resp = _clients["anthropic"].messages.create(model=model_id, max_tokens=max_tokens, messages=messages, **extra)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    if getattr(resp, "stop_reason", "") == "max_tokens":
        text += " [CUT OFF]"
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def _post_json(url, body, key_name):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {_key(key_name)}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode('utf-8', 'ignore')[:300]}")


def _openai(model_id, messages, max_tokens, effort=None):
    body = {"model": model_id, "messages": messages, "max_completion_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    data = _post_json("https://api.openai.com/v1/chat/completions", body, "OPENAI_API_KEY")
    choice = data["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if choice.get("finish_reason") == "length":
        text += " [CUT OFF]"
    u = data.get("usage", {})
    return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)   # completion includes reasoning tokens


def _openrouter(model_id, messages, max_tokens, effort=None, params=None, route=None):
    body = {"model": model_id, "messages": messages, "max_tokens": max_tokens}
    if effort:
        body["reasoning"] = {"effort": effort}       # keeps e.g. the Opus judge at low effort on the fallback too
    if params:
        body.update(params)                          # e.g. Qwen's recommended temperature, top_p, top_k...
    if route:
        body["provider"] = route                     # fixed provider, precision, and "must accept all settings"
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {_key('OPENROUTER_API_KEY')}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode('utf-8', 'ignore')[:300]}")
    if route and data.get("provider"):
        ROUTES_USED.add(f"openrouter:{data['provider']}")   # saved in the "route" column: which company answered
    choice = data["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if choice.get("finish_reason") == "length":
        text += " [CUT OFF]"
    u = data.get("usage", {})
    return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def _google(model_id, messages, max_tokens, effort=None):
    from google import genai
    from google.genai import types
    if "google" not in _clients:
        _clients["google"] = genai.Client(api_key=_key("GOOGLE_API_KEY"))
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in messages]
    resp = _clients["google"].models.generate_content(
        model=model_id, contents=contents, config=types.GenerateContentConfig(max_output_tokens=max_tokens))
    u = getattr(resp, "usage_metadata", None)
    text = (resp.text or "").strip()
    try:
        if "MAX_TOKENS" in str(resp.candidates[0].finish_reason):
            text += " [CUT OFF]"
    except (AttributeError, IndexError, TypeError):
        pass
    # thinking tokens are billed as output, so count them too
    out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return text, getattr(u, "prompt_token_count", 0) or 0, out


PROVIDERS = {"anthropic": _anthropic, "openai": _openai, "openrouter": _openrouter, "google": _google}


def chat(model_key, messages, max_tokens=16000, retries=8):
    main = MODELS[model_key]
    for attempt in range(retries):
        spec = main["fallback"] if (model_key in _switched and "fallback" in main) else main
        try:
            extra = {k: main[k] for k in ("params", "route") if k in main}     # only Qwen has these
            result = PROVIDERS[spec["provider"]](spec["id"], messages, main.get("max_tokens", max_tokens),
                                                 main.get("effort"), **extra)
            ROUTES_USED.add(spec["provider"])
            return result
        except Exception as e:
            err = str(e).lower()
            if spec is main and "fallback" in main and any(f in err for f in OUT_OF_CREDIT):
                _switched.add(model_key)
                print(f"  {model_key}: {main['provider']} credit ran out -> switching to {main['fallback']['provider']} "
                      f"({main['fallback']['id']}) for the rest of this run")
                continue
            if any(f in err[:40] for f in ("429", "529", "503", "502")) or any(f in err for f in TEMPORARY[1:5]):
                wait = min(300, 30 * 2 ** attempt)          # 30s, 60s, 120s, 240s, 300s...
                print(f"  busy / rate limited ({model_key}) -> waiting {wait}s, then retrying")
                time.sleep(wait)
                continue
            if any(f in err for f in FATAL):
                sys.exit(f"Stopping ({model_key}): {e}")
            wait = 15 * (attempt + 1)
            print(f"  error ({model_key}): {e} -> retrying in {wait}s")
            time.sleep(wait)
    return "", 0, 0


def parse_json(raw):
    """Pulls the first {...} block out of a model reply. Returns {} if there is none."""
    import re
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
