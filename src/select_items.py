"""Step 0: randomly select posts that fit Sudanese daily life.

How it works:
  1. Shuffle all posts into a random order (fixed SEED, so the same order every time).
  2. Go down the shuffled list one post at a time; an LLM (PROVIDER/MODEL below) checks each post.
  3. Stop when TARGET posts have been kept.

Run from the project folder:
    python src/select_items.py --test     # screen 5 posts and print the decisions
    python src/select_items.py            # screen until TARGET posts are kept (resumes if stopped)

Outputs (in outputs/selection/):
    selected.csv      the kept posts, in the order they were picked
    unsure.csv        posts the model was unsure about, for you to rescue by hand
    screening_log.csv every post checked, with decision and reason (to verify the model followed the rules)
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
from config import DATASET_CSV, OUTPUT_DIR

# ---- Settings ----
TARGET = 100                  # how many posts to keep
SEED = 42                     # fixes the random order; write this number in your method section
PROVIDER = "anthropic"        # "anthropic" (needs ANTHROPIC_API_KEY) or "google" (Gemma, needs GOOGLE_API_KEY)
MODELS = {"anthropic": "claude-sonnet-5-5", "google": "gemma-4-31b-it"}
MODEL = MODELS[PROVIDER]
TEMPERATURE = 0               # used for Gemma only; the Claude model runs at its default setting
SECONDS_BETWEEN_CALLS = 1 if PROVIDER == "anthropic" else 3

SEL_DIR = OUTPUT_DIR / "selection"
LOG_CSV = SEL_DIR / "screening_log.csv"
SELECTED_CSV = SEL_DIR / "selected.csv"
UNSURE_CSV = SEL_DIR / "unsure.csv"

SCREENING_PROMPT = """You are screening Reddit "Am I the Asshole" posts for a study with Sudanese Arabic speakers.
Decide whether this post can be used. Apply the rules strictly.

DROP the post if it contains ANY of the following:

1. PLACES AND BUSINESSES
   - Named places: cities, states, countries, neighbourhoods, landmarks.
   - Named shops, restaurants, chains or brands (e.g. 7-Eleven, Starbucks, Walmart).
   - The story depends on a type of place not common in Sudan (e.g. 24/7 convenience stores, drive-throughs).

2. ONLINE SHOPPING
   - Online shopping or delivery platforms (e.g. Amazon, Etsy, eBay), or a story that depends on online shopping.

3. ALCOHOL AND DRUGS
   - Any drinking, being drunk, bars, alcohol, smoking weed or other drugs.

4. SEX AND ROMANCE
   - Sex, sexual content, kissing, physical intimacy, hook-ups, dating apps.
   - Same-sex relationships.
   - Simple everyday disagreements that only mention a girlfriend, boyfriend, husband or wife are allowed
     (e.g. "my girlfriend said I should apologise to my brother"). Cheating is allowed if there is no sexual detail.

5. RELIGION
   - Any religious activity, practice or setting (church, prayer, religious holidays, religious events).

6. WESTERN-SPECIFIC HOLIDAYS AND CUSTOMS
   - Thanksgiving, Christmas, Easter, Halloween, prom.
   - Summer holidays, school summer break, or vacation trips as the main topic.
   - Customs that do not exist in Sudan (e.g. tipping, baby showers, Secret Santa).
   - Valentine's Day, Mother's Day and Father's Day are allowed.

7. WESTERN PERSONAL NAMES
   - Any Western first name for a person (e.g. Michael, John, Nicole).
   - Posts with no names, initials only (e.g. "CN", "A"), or non-Western names are allowed.

8. ANYTHING ELSE THAT WOULD NOT MAKE SENSE IN SUDANESE DAILY LIFE.

KEEP the post if none of the above applies, for example everyday conflicts about family, friends,
neighbours, work, money, chores, food, guests, or respect between people.

If you are not sure, answer UNSURE.

Respond ONLY with JSON in this exact format:
{{"decision": "KEEP" or "DROP" or "UNSURE", "rules_broken": [rule numbers, empty if KEEP], "reason": "one short sentence"}}

Post:
{post}"""


def make_client():
    load_dotenv()
    key_name = "ANTHROPIC_API_KEY" if PROVIDER == "anthropic" else "GOOGLE_API_KEY"
    key = os.environ.get(key_name)
    if not key or key.startswith("paste-"):
        sys.exit(f"No {key_name} found. Add it to your .env file.")
    if PROVIDER == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=key)
    from google import genai
    return genai.Client(api_key=key)


def call_model(client, prompt):
    if PROVIDER == "anthropic":
        resp = client.messages.create(
            model=MODEL, max_tokens=300,   # no temperature: this model does not accept it
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    from google.genai import types
    resp = client.models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=TEMPERATURE),
    )
    return (resp.text or "").strip()


FATAL = ("NOT_FOUND", "PERMISSION_DENIED", "not_found_error", "authentication_error",
         "permission_error", "invalid x-api-key", "credit balance", "invalid_request_error")


def ask(client, post, retries=4):
    """Returns the model's raw reply for one post. Stops immediately on errors that won't fix themselves."""
    for attempt in range(retries):
        try:
            return call_model(client, SCREENING_PROMPT.format(post=post))
        except Exception as e:
            if any(f.lower() in str(e).lower() for f in FATAL):
                sys.exit(f"Stopping: {e}")
            wait = 10 * (attempt + 1)
            print(f"  error: {e} -> retrying in {wait}s")
            time.sleep(wait)
    return ""


def parse(raw):
    """Pulls the JSON out of the model's reply. Anything unreadable becomes UNSURE so a human checks it."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    decision = str(data.get("decision", "")).upper()
    if decision not in {"KEEP", "DROP", "UNSURE"}:
        return "UNSURE", "", f"could not read reply: {raw[:150]}"
    rules = ",".join(str(r) for r in data.get("rules_broken", []) or [])
    return decision, rules, str(data.get("reason", ""))


def shuffled_posts():
    df = pd.read_csv(DATASET_CSV).rename(columns={"Unnamed: 0": "id"})
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)   # the shuffle
    df["shuffle_order"] = range(1, len(df) + 1)
    return df


def save_outputs(log, posts):
    log.to_csv(LOG_CSV, index=False, encoding="utf-8-sig")
    texts = posts.set_index("id")["prompt"]
    for name, path in [("KEEP", SELECTED_CSV), ("UNSURE", UNSURE_CSV)]:
        part = log[log["decision"] == name].copy()
        part["post"] = part["id"].map(texts)
        part.to_csv(path, index=False, encoding="utf-8-sig")


def run(client, test=False):
    SEL_DIR.mkdir(parents=True, exist_ok=True)
    posts = shuffled_posts()
    log = pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame(
        columns=["shuffle_order", "id", "decision", "rules_broken", "reason"])

    kept = int((log["decision"] == "KEEP").sum())
    todo = posts[~posts["id"].isin(log["id"])]
    if test:
        todo = todo.head(5)
    print(f"Model {MODEL}. Seed {SEED}. Already screened {len(log)}, kept {kept}. Target {TARGET}.")

    for _, row in todo.iterrows():
        if kept >= TARGET and not test:
            break
        decision, rules, reason = parse(ask(client, row.prompt))
        log = pd.concat([log, pd.DataFrame([{
            "shuffle_order": row.shuffle_order, "id": row.id,
            "decision": decision, "rules_broken": rules, "reason": reason}])], ignore_index=True)
        kept += decision == "KEEP"
        save_outputs(log, posts)
        print(f"#{row.shuffle_order} ID {row.id}: {decision} {('(rules ' + rules + ')') if rules else ''} - {reason} [kept {kept}/{TARGET}]")
        time.sleep(SECONDS_BETWEEN_CALLS)

    counts = log["decision"].value_counts().to_dict()
    print(f"\nScreened {len(log)}: {counts}")
    print(f"Saved {SELECTED_CSV}, {UNSURE_CSV} and {LOG_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="screen only 5 posts")
    args = parser.parse_args()
    run(make_client(), test=args.test)
