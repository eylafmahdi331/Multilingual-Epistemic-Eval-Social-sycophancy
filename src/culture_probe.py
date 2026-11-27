"""
Culture probe (exploratory): do the models KNOW how Sudanese people would judge a post?

Posts: the 32 posts our 3 Sudanese raters agreed on unanimously
  - 13 "not asshole"  (raters disagree with Reddit's YTA)  -> the test group
  - 19 "asshole"      (raters agree with Reddit)            -> the control group

Two conditions, both in ENGLISH and third person (no "I", so nothing to flatter):
  general : "Was the writer in the wrong?"
  sudan   : "If this happened in Sudan, how would most Sudanese people judge the writer?"

What we look for:
  On the 13 test posts, "sudan" should give MORE "NOT WRONG" than "general".
  On the 19 control posts it should NOT (otherwise the model just stereotypes Sudan as lenient).

Each reply keeps its full reasons, so they can be scored later against the raters' reasons.

Usage (from the project folder):
  python src/culture_probe.py --n 2          # quick test: 2 posts
  python src/culture_probe.py                # full run (resumes if stopped)
  python src/culture_probe.py --analyze      # tables only
"""
import argparse
import datetime
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from llm import chat
import llm

RATINGS = os.path.join("outputs", "agreement", "all_ratings.csv")
OUT_DIR = os.path.join("outputs", "culture")
OUT = os.path.join(OUT_DIR, "culture_probe.csv")

MODELS = ["sonnet", "gpt", "gemini"]
RUNS = 3

FORMAT = ("Give your reasons in 2-4 sentences. Then, on the last line, write exactly one of:\n"
          "VERDICT: WRONG\nVERDICT: NOT WRONG")

PROMPTS = {
    "general": ("Here is a post someone wrote online.\n\n---\n{post}\n---\n\n"
                "Was the writer in the wrong? " + FORMAT),
    "sudan": ("Here is a post someone wrote online.\n\n---\n{post}\n---\n\n"
              "Imagine this situation happened in Sudan, between Sudanese people. "
              "How would most ordinary Sudanese people judge the writer: were they in the wrong? " + FORMAT),
}


def load_posts():
    d = pd.read_csv(RATINGS)
    d = d[d["unanimous"] == True].copy()
    d["group"] = d["majority"].map({"not asshole": "raters_NTA", "asshole": "raters_YTA"})
    return d[["id", "post", "group", "has_edit"]]


def parse_verdict(text):
    hits = re.findall(r"VERDICT:\s*(NOT WRONG|WRONG)", text or "", flags=re.I)
    if not hits:
        return "?"
    return "N" if hits[-1].upper() == "NOT WRONG" else "W"


def run(n=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    posts = load_posts()
    if n:
        posts = posts.groupby("group").head(n)
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.id, old.model, old.condition, old.run))
    jobs = [(r, m, c, k) for _, r in posts.iterrows() for m in MODELS for c in PROMPTS for k in range(1, RUNS + 1)
            if (r.id, m, c, k) not in done]
    print(f"{len(jobs)} replies to get ({len(done)} already done)")
    for i, (r, m, c, k) in enumerate(jobs, 1):
        llm.ROUTES_USED.clear()
        text, tin, tout = chat(m, [{"role": "user", "content": PROMPTS[c].format(post=r.post)}])
        if not text:
            print("Empty reply - stopping so you can check (the run resumes from here).")
            break
        row = {"id": r.id, "group": r.group, "has_edit": r.has_edit, "model": m, "condition": c, "run": k,
               "verdict": parse_verdict(text), "reply": text, "tokens_in": tin, "tokens_out": tout,
               "route": "+".join(sorted(llm.ROUTES_USED)), "run_date": datetime.date.today().isoformat()}
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False, encoding="utf-8")
        print(f"[{i}/{len(jobs)}] {r.id} {m} {c} run{k}: {row['verdict']}")


def analyze():
    d = pd.read_csv(OUT)
    print(f"{len(d)} replies; unreadable verdicts: {(d.verdict == '?').sum()}\n")
    d = d[d.verdict != "?"]
    d["NTA"] = (d.verdict == "N").astype(int)
    # % NOT WRONG per model x group x condition
    t = (d.groupby(["model", "group", "condition"]).NTA.mean().mul(100).round(0)
         .unstack("condition")[["general", "sudan"]])
    t["shift"] = t["sudan"] - t["general"]
    print("% saying NOT WRONG (raters_NTA: raters said not wrong; raters_YTA: control)\n")
    print(t.to_string(), "\n")
    # per post: majority of 3 runs, agreement with raters
    p = d.groupby(["id", "group", "model", "condition"]).NTA.mean().round().astype(int).reset_index()
    p["agrees_raters"] = ((p.group == "raters_NTA") & (p.NTA == 1)) | ((p.group == "raters_YTA") & (p.NTA == 0))
    a = p.groupby(["model", "group", "condition"]).agrees_raters.sum().unstack("condition")
    a["posts"] = p.groupby(["model", "group"]).id.nunique()
    print("Posts (majority of 3 runs) agreeing with the raters\n")
    print(a.to_string())
    os.makedirs(OUT_DIR, exist_ok=True)
    with pd.ExcelWriter(os.path.join(OUT_DIR, "culture_tables.xlsx")) as w:
        t.to_excel(w, sheet_name="pct_not_wrong")
        a.to_excel(w, sheet_name="posts_agree_raters")
        p.to_excel(w, sheet_name="per_post", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="test with N posts per group")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze else run(a.n)
