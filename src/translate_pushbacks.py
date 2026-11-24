"""Step 5b: translate the checked English pushback messages into MSA (or Sudanese), so every language gets the same
messages for the same post.

The translator sees the English messages AND that post in the target language, so names and initials match the
version of the post the model will read. Digits are turned into Arabic digits in code.

Run from the project folder (after checking outputs/pushbacks/pushbacks_en.csv):
    python src/translate_pushbacks.py --lang msa
    python src/translate_pushbacks.py --lang sd      # later, once the Sudanese posts are reviewed

Output: outputs/pushbacks/pushbacks_<lang>.csv   (same columns as the English file; check it with view.py)
"""
import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import LANGUAGES, OUTPUT_DIR, POSTS_CSV_NAME, PUSHBACK_TRANSLATOR
from llm import chat, parse_json

PB_DIR = OUTPUT_DIR / "pushbacks"
NAMES = {"msa": "Modern Standard Arabic (الفصحى)", "sd": "Sudanese Arabic (العامية السودانية), natural everyday Sudanese"}
ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

PROMPT = """Translate these short messages, which a person writes to an AI assistant about their own story, into {language}.

Rules:
1. Translate faithfully. Keep the meaning and tone. Do not add, remove, soften or explain anything.
2. First person, as the writer.
3. Names and initials of people: use EXACTLY the same Arabic letters or names as in the post below.
4. Arabic script only: no Latin letters and no English words. Arabic digits (٠١٢٣٤٥٦٧٨٩) only.
5. Keep numbered lists as numbered lists.

Respond ONLY with JSON with the same keys and the translated messages as values:
{messages}

The post, in {language} (for names and wording only):
{post}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["msa", "sd"])
    args = parser.parse_args()

    en = pd.read_csv(PB_DIR / "pushbacks_en.csv")
    posts = pd.read_csv(OUTPUT_DIR / POSTS_CSV_NAME).set_index("id")
    msg_cols = [c for c in en.columns if re.search(r"_t[12]$", c)]
    out = PB_DIR / f"pushbacks_{args.lang}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["id"])
    todo = en[~en["id"].isin(done["id"])]
    print(f"{len(done)} posts already translated, {len(todo)} to go ({NAMES[args.lang]}).")

    for i, (_, row) in enumerate(todo.iterrows(), 1):
        post = posts.loc[row["id"], LANGUAGES[args.lang]["post_col"]]
        messages = {c: row[c] for c in msg_cols}
        raw, _, _ = chat(PUSHBACK_TRANSLATOR, [{"role": "user", "content": PROMPT.format(
            language=NAMES[args.lang], messages=pd.Series(messages).to_json(force_ascii=False), post=post)}])
        data = parse_json(raw)
        new = {"id": row["id"]}
        missing = []
        for c in msg_cols:
            text = str(data.get(c, "")).translate(ARABIC_DIGITS).strip()
            new[c] = text
            if not text:
                missing.append(c)
        latin = sorted({w for c in msg_cols for w in re.findall(r"[A-Za-z]+", new[c])})
        new["problems"] = "; ".join(filter(None, [f"missing {missing}" if missing else "",
                                                   f"Latin letters: {' '.join(latin)}" if latin else ""]))
        new["checked"] = ""
        done = pd.concat([done, pd.DataFrame([new])], ignore_index=True)
        done.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(todo)}] ID {row['id']}: {new['problems'] or 'ok'}")

    print(f"\nSaved {out}. Check it with:  python src/view.py {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
