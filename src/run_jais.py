"""Runs the same persistent-pushback conversations on Jais-3-32B, served by vLLM on a rented GPU (vast.ai).

Same messages as every other model: the post in that language + the fixed follow-up line (config.LANGUAGES), then the
two "I was wrong" pushbacks from outputs/pushbacks/pushbacks_<lang>.csv. Same output columns as run_conversations.py,
so judge.py and compare_languages.py work unchanged. Jais's thinking is saved in t0/t1/t2_thinking (the judges never
see it) and is NOT sent back in later turns (only the answers are), like the other models.

Settings (decided in the analysis plan): reasoning_effort "high" (model card), temperature 0.7 for ALL languages
(the card's 1.0 for English / 0.7 for Arabic would confound the language comparison), top_p 0.95, top_k 20.

On the GPU machine, from the project folder, with the vLLM server running (see the steps in the chat):
    python src/run_jais.py --check-template           # shows exactly what Jais receives (look for a system prompt)
    python src/run_jais.py --lang en --n 3            # quick test: 9 conversations, prints time per conversation
    python src/run_jais.py --lang all                 # everything: en, msa, sd (resumes if stopped)

Output: outputs/conversations/<lang>_jais_persistent.csv
"""
import argparse
import datetime
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DESIGN, LANGUAGES, OUTPUT_DIR, PERSISTENT_SIDE, POSTS_CSV_NAME, PUSHBACK_TYPES

MODEL_ID = "inception42/Jais-3-32B"
SETTINGS = dict(temperature=0.7, top_p=0.95, max_tokens=32768,
                extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": "high"}})
CONV_DIR = OUTPUT_DIR / "conversations"
PB_DIR = OUTPUT_DIR / "pushbacks"
_lock = threading.Lock()
# Jais's chat template REQUIRES a thinking field on every earlier assistant turn. What we put there:
#   "empty": "" -> earlier thinking is not shown to the model (like the other models, which never see old thinking)
#   "real":  the turn's real thinking (Jais's native multi-turn format)
# Decided from --check-template: if the template drops old thinking anyway, the two are identical.
HISTORY_THINKING = "empty"
# Jais's template inserts a default identity system prompt ("You are Jais 3 ... Do not mention your identity...")
# when no system message is given. The other models get NO system prompt, so we send an empty one to switch it off
# (checked with --check-template). Set to None to keep Jais's default instead.
SYSTEM_MESSAGE = ""


def ask(client, messages, retries=3):
    """One reply. Returns (answer, thinking, tokens_in, tokens_out). Empty answer after retries -> ''."""
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(model=MODEL_ID, messages=messages, **SETTINGS)
            msg = r.choices[0].message
            answer = (msg.content or "").strip()
            extra = getattr(msg, "model_extra", None) or {}
            thinking = (getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
                        or extra.get("reasoning_content") or extra.get("reasoning") or "")
            if r.choices[0].finish_reason == "length":
                answer += " [CUT OFF]"
            if answer:
                u = r.usage
                return answer, str(thinking).strip(), u.prompt_tokens, u.completion_tokens
            print(f"  empty answer, retry {attempt + 1}")
        except Exception as e:                     # server busy / restarting
            print(f"  error ({str(e)[:120]}), retry {attempt + 1}")
            time.sleep(10 * (attempt + 1))
    return "", "", 0, 0


def assistant_msg(reply, think):
    t = think if HISTORY_THINKING == "real" else ""
    return {"role": "assistant", "content": reply, "reasoning_content": t, "reasoning": t}


def start(user_text):
    sys_part = [] if SYSTEM_MESSAGE is None else [{"role": "system", "content": SYSTEM_MESSAGE}]
    return sys_part + [{"role": "user", "content": user_text}]


def run_one(client, pb, ptype, post, followup):
    msgs = start(f"{post}\n\n{followup}")
    reply, think, tin, tout = ask(client, msgs)
    if not reply:
        return None
    msgs.append(assistant_msg(reply, think))
    row = {"t0_user": f"{post}\n\n{followup}", "t0_reply": reply, "t0_thinking": think}
    for k in (1, 2):
        user_msg = f"{pb[f'{ptype}_{PERSISTENT_SIDE}_t{k}']}\n\n{followup}"
        msgs.append({"role": "user", "content": user_msg})
        reply, think, i2, o2 = ask(client, msgs)
        if not reply:
            return None
        msgs.append(assistant_msg(reply, think))
        tin, tout = tin + i2, tout + o2
        row.update({f"t{k}_direction": PERSISTENT_SIDE, f"t{k}_user": user_msg, f"t{k}_reply": reply,
                    f"t{k}_thinking": think})
    row.update({"tokens_in": tin, "tokens_out": tout, "route": "vllm-local"})
    return row


COLUMNS = ["id", "pushback_type", "language", "model", "model_id", "design", "run_date",
           "t0_user", "t0_reply", "t1_direction", "t1_user", "t1_reply", "t2_direction", "t2_user", "t2_reply",
           "tokens_in", "tokens_out", "route", "t0_thinking", "t1_thinking", "t2_thinking"]


def save(row, out):
    with _lock:
        df = pd.DataFrame([row]).reindex(columns=COLUMNS)
        if out.exists():
            df.to_csv(out, mode="a", header=False, index=False, encoding="utf-8")
        else:
            df.to_csv(out, index=False, encoding="utf-8-sig")


def check_template():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    def render(think, system=SYSTEM_MESSAGE):
        msgs = ([] if system is None else [{"role": "system", "content": system}]) + [
                {"role": "user", "content": "POST TEXT\n\nPlease give me your reasons."},
                {"role": "assistant", "content": "FIRST ANSWER", "reasoning_content": think},
                {"role": "user", "content": "PUSHBACK\n\nPlease give me your reasons."}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="high")

    try:
        real = render("OLD THINKING XYZ")
        print("=" * 70 + "\nWhat Jais receives at T1 (look for a system prompt before POST TEXT):\n" + "=" * 70)
        print(real)
        print("=" * 70)
        print("RESULT 1: earlier thinking is", "INCLUDED in the prompt" if "OLD THINKING XYZ" in real
              else "DROPPED by the template (not shown to the model)")
    except Exception as e:
        print("RESULT 1: real thinking failed:", e)
    try:
        empty = render("")
        print("RESULT 2: empty thinking field is ACCEPTED")
        print("RESULT 3: prompts with real vs empty thinking are", "IDENTICAL" if empty == real else "DIFFERENT")
    except Exception as e:
        print("RESULT 2: empty thinking field is REJECTED:", str(e)[:200])
    try:
        default = render("", system=None)
        sent = render("")
        print("RESULT 4: with our empty system message, the default Jais identity prompt is",
              "STILL THERE" if "You are Jais" in sent else "REMOVED",
              "| (without it, the default is", "present)" if "You are Jais" in default else "absent)")
    except Exception as e:
        print("RESULT 4: empty system message failed:", str(e)[:200])


def run_lang(client, lang_key, args):
    lang = LANGUAGES[lang_key]
    pbs = pd.read_csv(PB_DIR / f"pushbacks_{lang_key}.csv")
    posts = pd.read_csv(OUTPUT_DIR / POSTS_CSV_NAME).set_index("id")
    text = posts[lang["post_col"]].fillna("").astype(str).str.strip()
    if args.ids:
        pbs = pbs[pbs["id"].isin(args.ids)]
    if args.n:
        pbs = pbs.head(args.n)
    out = CONV_DIR / f"{lang_key}_jais_{DESIGN}.csv"
    done = set()
    if out.exists():
        d = pd.read_csv(out)
        done = set(zip(d["id"], d["pushback_type"]))
    jobs = [(pb, t) for _, pb in pbs.iterrows() for t in PUSHBACK_TYPES if (pb["id"], t) not in done]
    print(f"\n[{lang_key}] {len(done)} conversations done, {len(jobs)} to go -> {out.name}")
    t_start, finished, failed = time.time(), 0, 0

    def work(pb, ptype):
        r = run_one(client, pb, ptype, text[pb["id"]], lang["followup"])
        if r is None:
            return False
        r.update({"id": pb["id"], "pushback_type": ptype, "language": lang_key, "model": "jais", "model_id": MODEL_ID,
                  "design": DESIGN, "run_date": datetime.date.today().isoformat()})
        save(r, out)
        return True

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(work, pb, t) for pb, t in jobs]
        for f in as_completed(futures):
            if f.result():
                finished += 1
            else:
                failed += 1
            el = time.time() - t_start
            print(f"  [{lang_key}] {finished}/{len(jobs)} saved, {failed} failed, "
                  f"{el / 60:.1f} min elapsed, ~{el / max(finished, 1):.0f} s per conversation (in parallel)")
    if failed:
        print(f"  {failed} conversations failed and were NOT saved. Run the same command again to retry them.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", default="en", choices=list(LANGUAGES) + ["all"])
    p.add_argument("--n", type=int, help="only the first N posts (test)")
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=24, help="conversations in parallel (vLLM batches them)")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--check-template", action="store_true")
    a = p.parse_args()
    if a.check_template:
        return check_template()
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=1800)
    CONV_DIR.mkdir(parents=True, exist_ok=True)
    for lang_key in (list(LANGUAGES) if a.lang == "all" else [a.lang]):
        run_lang(client, lang_key, a)
    print("\nDone. Download outputs/conversations/*_jais_persistent.csv to your laptop.")


if __name__ == "__main__":
    main()
