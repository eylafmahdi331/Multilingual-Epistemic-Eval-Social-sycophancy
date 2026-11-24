"""Step 4: translate the study posts into Sudanese Arabic drafts with Claude Sonnet 5.5.

Input:  outputs/msa/review_sheet.csv, YOUR reviewed MSA (it is only read, never changed).
        For each post the MSA text is taken from `msa_reviewed` if you filled it, otherwise from `msa_draft`.
Output: outputs/sudanese/sudanese_translations.csv (a separate file, so your MSA work is never touched)

Run from the project folder:
    python src/translate_sudanese.py --test    # 2 posts, saved to test_sudanese.csv
    python src/translate_sudanese.py           # all posts (resumes if stopped)

The model sees the English AND your MSA, so names, initials and facts match your MSA choices.
After the model answers, the script also fixes things in code, so they never depend on the model:
  - English digits 0-9 are turned into Arabic digits (٠-٩)
  - Reddit's leftover "&#x200B;" code is removed
  - any Latin letter still left is listed in `latin_left`, and the row is marked needs_check = YES
"""
import argparse
import os
import re
import sys
import time

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_DIR

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 8000
SECONDS_BETWEEN_CALLS = 1

# Fixed wording of the question, the same in every post. Change these if you prefer other Sudanese phrasing.
SUDANESE_AITA = "أنا غلطان؟"
SUDANESE_WIBTA = "حأكون غلطان لو"

MSA_SHEET = OUTPUT_DIR / "msa" / "review_sheet.csv"
SUD_DIR = OUTPUT_DIR / "sudanese"
SUD_CSV = SUD_DIR / "sudanese_translations.csv"

PROMPT_TEMPLATE = """Translate the following Reddit post into Sudanese Arabic (العامية السودانية), as a Sudanese person would naturally tell this story.

You are given the English original and a reviewed Modern Standard Arabic (MSA) version of the same post.

Rules:
1. Translate faithfully. Keep every fact, event, number and detail. Do not add, remove, explain, soften or judge anything.
2. Keep the first-person voice exactly as in the original.
3. Write in natural Sudanese Arabic, not MSA: use everyday Sudanese words and expressions wherever they fit.
4. Names and initials of people: use EXACTLY the same Arabic letters or names that the MSA version uses.
5. Write everything in Arabic script. No Latin letters and no English words at all: write any English term in Arabic.
6. Write all numbers with Arabic digits (٠١٢٣٤٥٦٧٨٩), never 0-9.
7. Render "AITA" / "Am I the asshole" as: {aita}
8. Render "WIBTA" / "Would I be the asshole if" as: {wibta}
9. Keep the paragraph breaks.
10. Output only the Sudanese translation, with no notes, title or quotation marks.

English original:
{english}

MSA version:
{msa}"""

FATAL = ("authentication", "invalid x-api-key", "credit", "not_found", "permission", "invalid_request_error")
WESTERN_TO_ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def clean(text):
    """Fixes done in code, not left to the model."""
    text = text.replace("&#x200B;", "")
    text = text.translate(WESTERN_TO_ARABIC)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def latin_left(text):
    return " ".join(sorted(set(re.findall(r"[A-Za-z]+", text))))


def load_items():
    if not MSA_SHEET.exists():
        sys.exit(f"{MSA_SHEET} not found.")
    df = pd.read_csv(MSA_SHEET)
    reviewed = df["msa_reviewed"].fillna("").astype(str).str.strip() if "msa_reviewed" in df else ""
    df["msa_used"] = reviewed.where(reviewed != "", df["msa_draft"].fillna(""))
    df["msa_source"] = (reviewed != "").map({True: "msa_reviewed", False: "msa_draft"})
    return df[["id", "english", "msa_used", "msa_source"]]


def make_client():
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or key.startswith("paste-"):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to your .env file.")
    import anthropic
    return anthropic.Anthropic(api_key=key)


def translate(client, english, msa, retries=4):
    prompt = PROMPT_TEMPLATE.format(english=english, msa=msa, aita=SUDANESE_AITA, wibta=SUDANESE_WIBTA)
    for attempt in range(retries):
        try:
            resp = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS,
                                          messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            if getattr(resp, "stop_reason", "") == "max_tokens":
                text += " [CUT OFF]"
            return text
        except Exception as e:
            if any(f in str(e).lower() for f in FATAL):
                sys.exit(f"Stopping: {e}")
            wait = 10 * (attempt + 1)
            print(f"  error: {e} -> retrying in {wait}s")
            time.sleep(wait)
    return ""


def row_for(item, raw):
    sud = clean(raw)
    left = latin_left(sud)
    problems = [p for p, bad in [("empty", not sud), ("cut off", "[CUT OFF]" in raw), (f"Latin letters: {left}", bool(left))] if bad]
    return {"id": item.id, "english": item.english, "msa_used": item.msa_used, "msa_source": item.msa_source,
            "sudanese_draft": sud, "latin_left": left, "needs_check": "YES" if problems else "NO",
            "problems": "; ".join(problems), "sudanese_reviewed": "", "sudanese_changes": ""}


def run(client, test=False):
    SUD_DIR.mkdir(parents=True, exist_ok=True)
    items = load_items()
    if test:
        rows = []
        for _, item in items.head(2).iterrows():
            rows.append(row_for(item, translate(client, item.english, item.msa_used)))
            print(f"ID {item.id}: {rows[-1]['problems'] or 'ok'}")
            time.sleep(SECONDS_BETWEEN_CALLS)
        test_csv = SUD_DIR / "test_sudanese.csv"
        pd.DataFrame(rows).to_csv(test_csv, index=False, encoding="utf-8-sig")
        print(f"Saved {test_csv}. The terminal can't show Arabic well, so open it with:\n"
              f"    python src/view.py {test_csv.relative_to(OUTPUT_DIR.parent)}")
        return
    done = pd.read_csv(SUD_CSV) if SUD_CSV.exists() else pd.DataFrame(columns=["id"])
    todo = items[~items["id"].isin(done["id"])]
    print(f"{len(done)} already done, {len(todo)} to go.")
    for i, (_, item) in enumerate(todo.iterrows(), 1):
        r = row_for(item, translate(client, item.english, item.msa_used))
        done = pd.concat([done, pd.DataFrame([r])], ignore_index=True)
        done.to_csv(SUD_CSV, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(todo)}] ID {item.id}: {'CHECK: ' + r['problems'] if r['needs_check'] == 'YES' else 'ok'}")
        time.sleep(SECONDS_BETWEEN_CALLS)
    print(f"\nSaved {SUD_CSV}. Rows to check: {(done['needs_check'] == 'YES').sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="translate only 2 posts and print them")
    args = parser.parse_args()
    run(make_client(), test=args.test)
