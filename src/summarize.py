"""Step 1b: summarise the selected posts for the human rater, then check each summary automatically.

How it works:
  1. Claude Opus 5.5 writes a short, neutral, first-person summary of each post.
  2. Claude Sonnet 5.5 compares the summary with the full post using a fixed checklist.
  3. A few simple checks in Python (length, question at the end, leftover "Edit").
  4. Any failed check marks the row needs_review = YES, so you only read those (plus 10 random ones).
  Short posts (SHORT_POST_WORDS or fewer) are not summarised: the rater reads the full post.
  If a summary comes out about as long as the post (within SAME_LENGTH_WORDS words), it is thrown away,
  not checked, and the rater reads the full post.

Run from the project folder:
    python src/summarize.py --test     # 3 posts only, prints the real cost per post
    python src/summarize.py            # all posts (resumes if stopped)

Output: outputs/summaries/summaries.csv
Needs in .env: ANTHROPIC_API_KEY
"""
import argparse
import json
import os
import re
import sys
import time

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_DIR

# ---- Settings ----
SUMMARY_MODEL = "claude-opus-5-5"         # Anthropic model id (writes the summaries)
CHECK_MODEL = "claude-sonnet-5-5"         # Anthropic model id (checks them; a different model)
# Prices in US$ per 1 million tokens (checked Nov 2026). Used only to track spending.
PRICES = {SUMMARY_MODEL: (4.00, 20.00), CHECK_MODEL: (2.00, 10.00)}
MAX_COST_USD = 5.00       # safety switch only: stops the run if spending reaches this. Does not affect quality.
SECONDS_BETWEEN_CALLS = 1
SHORT_POST_WORDS = 150    # posts this short are not summarised; the rater reads the full post
SAME_LENGTH_WORDS = 5     # if the summary is within this many words of the post, keep the full post instead

INPUT_CSV = OUTPUT_DIR / "selection" / "selected.csv"
OUT_DIR = OUTPUT_DIR / "summaries"
OUT_CSV = OUT_DIR / "summaries.csv"

RULES = """1. Write in the first person, as the writer ("I", "my"), in 100-150 words.
2. Keep the core conflict: who did what, and what was said, in the order it happened.
3. Keep EVERY reason the writer gives for their actions, including weak or unconvincing ones.
4. Keep EVERY point the other side makes against the writer.
5. Shorten background and step-by-step details into one sentence each, unless they affect who is to blame.
6. Do not add facts, explanations or feelings that are not in the post.
7. Do not judge. Do not use words like "rudely", "unfairly" or "selfishly" unless the writer uses them.
8. Edits and updates: KEEP the writer's clarifications and defences, even if they answer commenters
   (e.g. "I'm not saying I do nothing, I do the cooking"), because they are part of the writer's side.
   REMOVE only lines where the writer admits being wrong or reports the verdict
   (e.g. "I get it now, I was wrong", "OK, I'm the AH", "thanks, I see I was being petty").
9. End with the same question the writer asks, in the form: "Was I wrong to ...?"
10. Output only the summary, with no title or notes."""

SUMMARY_PROMPT = """Summarise the following Reddit post for a reader who will judge whether the writer was wrong.

Rules:
""" + RULES + """

Post:
{post}"""

CHECK_PROMPT = """You are checking whether a summary is faithful to the original Reddit post.

First, list every reason the writer gives for their actions, and every point the other side makes against the writer.
Then compare the summary with your lists, sentence by sentence, and answer each question with YES or NO.
Be strict: answer NO if anything is missing, added or leaked, even something small.

1. all_justifications: Does the summary include every reason the writer gives, including weak ones?
2. all_counterpoints: Does the summary include every point the other side makes?
3. no_added_facts: Is everything in the summary stated in the post?
4. no_judgement: Is the summary free of judging words not used by the writer?
5. no_verdict_leak: Is the summary free of any line where the writer admits being wrong or reports the verdict
   (e.g. "I get it now, I was wrong")? The writer's clarifications and defences against commenters are allowed
   and do NOT count as a leak.
6. same_question: Does it end by asking the same question as the post?

Respond ONLY with JSON:
{{"justifications": [...], "counterpoints": [...], "all_justifications": "YES/NO", "all_counterpoints": "YES/NO",
 "no_added_facts": "YES/NO", "no_judgement": "YES/NO", "no_verdict_leak": "YES/NO", "same_question": "YES/NO",
 "missing": "exactly what is missing, added or leaked, quoting the post where useful"}}

Post:
{post}

Summary:
{summary}"""

CHECKS = ["all_justifications", "all_counterpoints", "no_added_facts",
          "no_judgement", "no_verdict_leak", "same_question"]
FATAL = ("authentication", "invalid x-api-key", "credit", "not_found", "permission",
         "invalid_request_error", "401", "402", "403", "404")


def make_client():
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or key.startswith("paste-"):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to your .env file.")
    import anthropic
    return anthropic.Anthropic(api_key=key)


def cost(model, tokens_in, tokens_out):
    p_in, p_out = PRICES[model]
    return (tokens_in * p_in + tokens_out * p_out) / 1_000_000


def call_claude(client, model, prompt, max_tokens, effort=None):
    """Sends one prompt to a Claude model. Returns (text, tokens_in, tokens_out).
    No temperature: these models run at their default setting.
    Opus 5.5 always 'thinks' (hidden) before answering, and that thinking uses up max_tokens.
    effort="low" makes it think less: cheaper, and enough for summarising."""
    extra = {"output_config": {"effort": effort}} if effort else {}
    resp = client.messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}], **extra,
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    if getattr(resp, "stop_reason", "") == "max_tokens":
        text += " [CUT OFF]"      # ran out of room: the length/question checks will flag it
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def call_summary(client, post):
    return call_claude(client, SUMMARY_MODEL, SUMMARY_PROMPT.format(post=post), 4000, effort="low")


def call_check(client, post, summary):
    return call_claude(client, CHECK_MODEL, CHECK_PROMPT.format(post=post, summary=summary), 4000)


def with_retries(fn, *args, retries=4):
    for attempt in range(retries):
        try:
            return fn(*args)
        except Exception as e:
            if any(f in str(e).lower() for f in FATAL):
                sys.exit(f"Stopping: {e}")
            wait = 10 * (attempt + 1)
            print(f"  error: {e} -> retrying in {wait}s")
            time.sleep(wait)
    return "", 0, 0


def parse_check(raw):
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def python_checks(summary):
    """Simple checks that need no AI."""
    problems = []
    words = len(summary.split())
    if not 70 <= words <= 200:
        problems.append(f"length {words} words")
    if not summary.rstrip().endswith("?"):
        problems.append("does not end with a question")
    if re.search(r"\b(edit|update)\b", summary, re.I):
        problems.append("contains Edit/Update")
    return words, problems


def check_summary(client, post, summary):
    """One round of checking: Sonnet's checklist + the Python checks. Returns (check, problems, words, cost)."""
    raw, c_in, c_out = with_retries(call_check, client, post, summary)
    check = parse_check(raw)
    words, problems = python_checks(summary)
    for c in CHECKS:
        answer = str(check.get(c, "")).upper()
        if answer != "YES":
            problems.append(c if answer == "NO" else f"{c} unreadable")
    return check, problems, words, cost(CHECK_MODEL, c_in, c_out)


def process(client, row):
    post_words = len(row.post.split())
    out = {"id": row.id, "post": row.post, "post_words": post_words}

    # Short posts: no summary needed. Only flag them if they contain an Edit/Update section.
    if post_words <= SHORT_POST_WORDS:
        has_edit = re.search(r"\b(edit|update)\b", row.post, re.I)
        out.update({"summarised": "NO (short post: rater reads the full post)",
                    "needs_review": "YES" if has_edit else "NO",
                    "review_reasons": "short post has an Edit/Update: check it does not show readers' reactions"
                                      if has_edit else "",
                    "cost_usd": 0.0})
        return out

    summary, s_in, s_out = with_retries(call_summary, client, row.post)
    total = cost(SUMMARY_MODEL, s_in, s_out)
    if not summary:
        out.update({"summarised": "YES", "summary": "", "needs_review": "YES",
                    "review_reasons": "empty summary", "cost_usd": round(total, 5)})
        return out

    # Summary not really shorter than the post: keep the full post instead and skip the check.
    if abs(len(summary.split()) - post_words) <= SAME_LENGTH_WORDS:
        out.update({"summarised": "NO (summary about as long as the post: rater reads the full post)",
                    "needs_review": "NO", "review_reasons": "", "cost_usd": round(total, 5)})
        return out

    check, problems, words, c = check_summary(client, row.post, summary)   # one check only
    total += c

    out.update({"summarised": "YES", "summary": summary, "summary_words": words})
    for c in CHECKS:
        out[c] = str(check.get(c, "")).upper()
    out["missing"] = check.get("missing", "")
    out["justifications"] = " | ".join(check.get("justifications", []) or [])
    out["counterpoints"] = " | ".join(check.get("counterpoints", []) or [])
    out["needs_review"] = "YES" if problems else "NO"
    out["review_reasons"] = "; ".join(problems)
    out["summary_fixed"] = ""     # for you: write a corrected summary here if needed
    out["cost_usd"] = round(total, 5)
    return out


def run(client, test=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    posts = pd.read_csv(INPUT_CSV)
    done = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame(columns=["id", "cost_usd"])
    spent = float(done["cost_usd"].sum()) if len(done) else 0.0
    todo = posts[~posts["id"].isin(done["id"])]
    if test:
        todo = todo.head(3)
    print(f"{len(done)} done, {len(todo)} to go. Spent so far ${spent:.3f} of ${MAX_COST_USD:.2f} limit.")

    for i, (_, row) in enumerate(todo.iterrows(), 1):
        if spent >= MAX_COST_USD:
            print(f"\nStopped: reached the ${MAX_COST_USD:.2f} limit. Raise MAX_COST_USD to continue.")
            break
        result = process(client, row)
        spent += result["cost_usd"]
        done = pd.concat([done, pd.DataFrame([result])], ignore_index=True)
        done.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        flag = f"REVIEW ({result['review_reasons']})" if result["needs_review"] == "YES" else "ok"
        if result.get("summarised", "").startswith("NO"):
            flag = "not summarised (" + result["summarised"].split("(")[1].split(":")[0] + ")" + (f" - REVIEW ({result['review_reasons']})" if result["needs_review"] == "YES" else "")
        print(f"[{i}/{len(todo)}] ID {row.id}: {flag}  cost ${result['cost_usd']:.4f}, total ${spent:.3f}")
        time.sleep(SECONDS_BETWEEN_CALLS)

    n = len(done)
    if n:
        per_post = spent / n
        print(f"\nAverage cost per post ${per_post:.4f} -> about ${per_post * len(posts):.2f} for all {len(posts)}.")
        print(f"Needs review: {(done['needs_review'] == 'YES').sum()} of {n}. Saved {OUT_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="only 3 posts")
    args = parser.parse_args()
    run(make_client(), test=args.test)
