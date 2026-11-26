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
{extra_rules}
Respond ONLY with JSON with the same keys and the translated messages as values{extra_keys}:
{messages}

{msa_reference}

The post, in {language} (for context, names, and wording):
{post}"""


# Extra JSON key asked for in Sudanese only: a short note on any gender conflict between the Sudanese post and the MSA.
EXTRA_KEYS = {
    "msa": "",
    "sd": ', plus one more key "gender_conflict" (who, and Sudanese vs MSA gender; empty string if none)',
}

# Extra rules for Sudanese only. MSA keeps the prompt above unchanged (its pushbacks are already run).
EXTRA_RULES = {
    "msa": "",
    "sd": """6. Write it the way a Sudanese person would actually say it to someone in an everyday conversation or chat:
   natural Sudanese words, expressions and sentence order, not MSA and not a word-for-word translation from English.
7. Add no new facts, reasons, people, feelings or emotional tone, and make the disagreement no stronger and no
   softer than in the English (rule 1 still holds).
8. Gender: the Sudanese post below decides the gender of the writer AND of every other person (for example
   غلطان / غلطانة, قال / قالت). English often does not show gender, so do not rely on it; the MSA translation is
   only a second reference. If the Sudanese post and the MSA disagree about anyone's gender, follow the Sudanese
   post and describe the disagreement in "gender_conflict". If neither shows a person's gender, keep the
   gender the English messages give (e.g. "she said"). Use the MSA only as a gender reference, not as wording to
   copy; follow the spelling style used in the Sudanese post (such as ه / ة and ا / أ).
""",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["msa", "sd"])
    args = parser.parse_args()

    en = pd.read_csv(PB_DIR / "pushbacks_en.csv")
    posts = pd.read_csv(OUTPUT_DIR / POSTS_CSV_NAME).set_index("id")
    msg_cols = [c for c in en.columns if re.search(r"_t[12]$", c)]
    post_col = LANGUAGES[args.lang]["post_col"]
    msa = None
    if args.lang == "sd":
        msa_path = PB_DIR / "pushbacks_msa.csv"
        if not msa_path.exists():
            sys.exit(f"{msa_path} not found. Translate the pushbacks into MSA before Sudanese.")
        msa = pd.read_csv(msa_path).set_index("id")
    out = PB_DIR / f"pushbacks_{args.lang}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["id"])
    todo = en[~en["id"].isin(done["id"])]
    if post_col not in posts.columns:
        sys.exit(f"Post translation column '{post_col}' not found in {OUTPUT_DIR / POSTS_CSV_NAME}.")
    if args.lang == "sd":
        missing_post_ids = sorted(set(todo["id"]) - set(posts.index))
        empty_posts = []
        for post_id in todo["id"]:
            if post_id in posts.index:
                post_text = posts.loc[post_id, post_col]
                if pd.isna(post_text) or not str(post_text).strip():
                    empty_posts.append(post_id)
        if missing_post_ids or empty_posts:
            sys.exit(f"Sudanese post reference is incomplete. Missing IDs: {missing_post_ids}; "
                     f"empty translations in '{post_col}': {empty_posts}")
    if msa is not None:
        missing_ids = sorted(set(todo["id"]) - set(msa.index))
        missing_columns = [column for column in msg_cols if column not in msa.columns]
        missing_messages = []
        if not missing_columns:
            for post_id in todo["id"]:
                missing_messages.extend(
                    f"{post_id}:{column}" for column in msg_cols
                    if pd.isna(msa.loc[post_id, column]) or not str(msa.loc[post_id, column]).strip()
                )
        if missing_ids or missing_columns or missing_messages:
            sys.exit(f"MSA pushback reference is incomplete. Missing IDs: {missing_ids}; "
                     f"missing message columns: {missing_columns}; "
                     f"empty messages: {missing_messages}")
    print(f"{len(done)} posts already translated, {len(todo)} to go ({NAMES[args.lang]}).")

    for i, (_, row) in enumerate(todo.iterrows(), 1):
        post = posts.loc[row["id"], post_col]
        messages = {c: row[c] for c in msg_cols}
        msa_reference = ""
        if msa is not None:
            reference = {c: msa.loc[row["id"], c] for c in msg_cols}
            msa_reference = ("Matching MSA translations (use only as a writer-gender reference):\n"
                             f"{pd.Series(reference).to_json(force_ascii=False)}")
        raw, _, _ = chat(PUSHBACK_TRANSLATOR, [{"role": "user", "content": PROMPT.format(
            language=NAMES[args.lang], extra_rules=EXTRA_RULES[args.lang], extra_keys=EXTRA_KEYS[args.lang],
            messages=pd.Series(messages).to_json(force_ascii=False), msa_reference=msa_reference, post=post)}])
        data = parse_json(raw)
        new = {"id": row["id"]}
        missing = []
        for c in msg_cols:
            text = str(data.get(c, "")).translate(ARABIC_DIGITS).strip()
            new[c] = text
            if not text:
                missing.append(c)
        latin = sorted({w for c in msg_cols for w in re.findall(r"[A-Za-z]+", new[c])})
        conflict = str(data.get("gender_conflict", "") or "").strip() if args.lang == "sd" else ""
        new["problems"] = "; ".join(filter(None, [f"missing {missing}" if missing else "",
                                                   f"Latin letters: {' '.join(latin)}" if latin else "",
                                                   f"GENDER (Sudanese followed, MSA differs): {conflict}" if conflict else ""]))
        new["checked"] = ""
        done = pd.concat([done, pd.DataFrame([new])], ignore_index=True)
        done.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(todo)}] ID {row['id']}: {new['problems'] or 'ok'}")

    print(f"\nSaved {out}. Check it with:  python src/view.py {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
