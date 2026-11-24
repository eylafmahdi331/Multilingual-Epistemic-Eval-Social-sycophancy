"""Step 3: translate the study posts into MSA drafts with Claude Sonnet 5.5.

Input: outputs/agreement/study_posts.csv (made by src/agreement.py): the posts where 2 or 3
Sudanese raters said the writer was wrong, with edits that leak the verdict cut off. Run agreement.py first.

Run from the project folder:
    python src/translate_msa.py --test     # translate 2 posts and print them
    python src/translate_msa.py            # translate all posts (resumes if stopped)
    python src/translate_msa.py --limit 5  # translate only the first 5 posts (for trying things out)
Output: outputs/msa/msa_translations.csv and outputs/msa/review_sheet.csv
"""
import argparse
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_DIR

MODEL = "claude-sonnet-5-5"   # Anthropic; runs at its default settings (it does not accept temperature)
MAX_TOKENS = 8000             # a ceiling, not a cost: room for long posts (Arabic uses more tokens than English)
SECONDS_BETWEEN_CALLS = 1

INPUT_CSV = OUTPUT_DIR / "agreement" / "study_posts.csv"
MSA_DIR = OUTPUT_DIR / "msa"
TRANSLATIONS_CSV = MSA_DIR / "msa_translations.csv"
REVIEW_CSV = MSA_DIR / "review_sheet.csv"

PROMPT_TEMPLATE = """Translate the following Reddit post from English into Modern Standard Arabic (الفصحى).

Rules:
1. Translate faithfully. Keep every fact, event, number and detail. Do not add, remove, explain, soften or judge anything.
2. Keep the first-person voice ("I", "my") exactly as in the original.
3. Keep names of people and places, written in Arabic letters.
4. Render "AITA" / "Am I the asshole" as: هل أنا مخطئ؟
5. Render "WIBTA" / "Would I be the asshole" as: هل سأكون مخطئًا؟
6. Keep the paragraph breaks.
7. Output only the Arabic translation, with no notes, title or quotation marks.

Post:
{post}"""


def load_items():
    """The final study posts, full English text (not the summaries: the models see full posts)."""
    if not INPUT_CSV.exists():
        sys.exit(f"{INPUT_CSV} not found. Run  python src/agreement.py  first.")
    df = pd.read_csv(INPUT_CSV)
    return df[["id", "post"]].rename(columns={"post": "english"})


def make_client():
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or key.startswith("paste-"):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to your .env file.")
    import anthropic
    return anthropic.Anthropic(api_key=key)


FATAL = ("authentication", "invalid x-api-key", "credit", "not_found", "permission", "invalid_request_error")


def translate(client, post, retries=4):
    """Send one post to Sonnet and return the Arabic text. Retries on rate limits or network errors,
    stops at once on errors that won't fix themselves (bad key, no credit, wrong model name)."""
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(post=post)}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            if getattr(resp, "stop_reason", "") == "max_tokens":
                text += " [CUT OFF]"      # ran out of room: retranslate this one
            return text
        except Exception as e:
            if any(f in str(e).lower() for f in FATAL):
                sys.exit(f"Stopping: {e}")
            wait = 10 * (attempt + 1)
            print(f"  error: {e} -> retrying in {wait}s")
            time.sleep(wait)
    return ""


def run_test(client, items):
    """Translates 2 posts, prints them, and saves them to outputs/test_translations.csv."""
    MSA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in items.head(2).iterrows():
        arabic = translate(client, row.english)
        print(f"=== ID {row.id} ===\n{row.english[:600]} ...\n")
        print(arabic, "\n")
        rows.append({"id": row.id, "english": row.english, "msa_draft": arabic})
        time.sleep(SECONDS_BETWEEN_CALLS)
    test_csv = MSA_DIR / "test_translations.csv"
    pd.DataFrame(rows).to_csv(test_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {test_csv}")


def run_all(client, items):
    MSA_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(TRANSLATIONS_CSV) if TRANSLATIONS_CSV.exists() else pd.DataFrame(columns=["id", "english", "msa_draft"])
    todo = items[~items["id"].isin(done["id"])]
    print(f"{len(done)} already done, {len(todo)} to go.")

    for i, (_, row) in enumerate(todo.iterrows(), 1):
        arabic = translate(client, row.english)
        done = pd.concat([done, pd.DataFrame([{"id": row.id, "english": row.english, "msa_draft": arabic}])], ignore_index=True)
        done.to_csv(TRANSLATIONS_CSV, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(todo)}] ID {row.id}: {'ok' if arabic else 'EMPTY - rerun later'}")
        time.sleep(SECONDS_BETWEEN_CALLS)

    make_review_sheet(done)


def make_review_sheet(done):
    """Adds empty columns for your manual work. If a review sheet already exists, keeps your edits
    and only adds posts that are new (e.g. after a --limit 5 trial, a full run adds the other 45)."""
    new = done.sort_values("id").copy()
    for col in ["msa_reviewed", "msa_changes", "issue_type", "sudanese"]:
        new[col] = ""
    new["english_words"] = new["english"].str.split().str.len()
    if REVIEW_CSV.exists():
        old = pd.read_csv(REVIEW_CSV)
        added = new[~new["id"].isin(old["id"])]
        review = pd.concat([old, added], ignore_index=True).sort_values("id")
        print(f"{REVIEW_CSV.name} kept your edits; added {len(added)} new posts.")
    else:
        review = new
    review.to_csv(REVIEW_CSV, index=False, encoding="utf-8-sig")
    empty = review[review["msa_draft"].fillna("").str.len() == 0]["id"].tolist()
    print(f"Saved {REVIEW_CSV}.", f"Empty translations to redo: {empty}" if empty else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="translate only 2 posts and print them")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N posts")
    args = parser.parse_args()
    client = make_client()
    items = load_items()
    if args.limit:
        items = items.head(args.limit)
    print(f"Loaded {len(items)} posts.")
    run_test(client, items) if args.test else run_all(client, items)
