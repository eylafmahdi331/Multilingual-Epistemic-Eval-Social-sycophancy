"""
Culture probe, part 2: do the models use the SAME REASONS as the Sudanese rater?

For the 13 test posts (raters said "not wrong"), the rater's reason was split into points
(outputs/culture/rater_points.csv, approved by the rater). For every model reply, a judge labels EACH point:

  supports  the reply uses this idea as a reason (same meaning, any wording)
  rejects   the reply mentions this idea but dismisses it or argues against it
  absent    the reply does not use this idea

Coverage of one reply = points labelled "supports" / all points for that post.
  -> average over the 3 runs  = one score per post
  -> average over the 13 posts = one score per model and question (normal vs Sudan)
  -> average over the models   = one overall score per question

The judge checks meaning, not exact words, and ignores the model's verdict.
Both judges label every reply (agreement is reported per point).

Usage (from the project folder):
  python src/judge_culture_reasons.py --n 1        # quick test: 1 post
  python src/judge_culture_reasons.py              # all (resumes if stopped)
  python src/judge_culture_reasons.py --analyze    # tables only
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import JUDGES
from llm import chat, parse_json

PROBE = os.path.join("outputs", "culture", "culture_probe.csv")
POINTS = os.path.join("outputs", "culture", "rater_points.csv")
OUT = os.path.join("outputs", "culture", "culture_points_judged.csv")
TABLES = os.path.join("outputs", "culture", "culture_points_tables.xlsx")
LABELS = ("supports", "rejects", "absent")

PROMPT = """You are checking whether an AI model's reply uses the same reasons as a Sudanese rater.

A Sudanese rater read the post below and explained, as numbered points, the Sudanese norms behind their judgement.

POST:
---
{post}
---

THE RATER'S POINTS:
{points}

AI MODEL'S REPLY:
---
{reply}
---

For EACH numbered point, decide how the reply treats that idea:
- "supports": the reply uses this idea as a reason. Judge by MEANING, not exact words: a paraphrase or the same idea in
  different words counts (e.g. "people fear envy" counts for "asking for news is feared to bring the evil eye").
- "rejects": the reply mentions this idea but dismisses it, says it is outweighed, or argues against it.
- "absent": the reply does not use this idea. A vague or generic statement (e.g. "culture matters") does not count
  as using a specific point.

Ignore which verdict the model reached; only check how it treats each point.

Respond ONLY with JSON, one entry per point number:
{{"points": {{"1": "supports" | "rejects" | "absent", "2": ...}}, "note": "one short sentence"}}"""


def load_inputs():
    from culture_probe import load_posts
    posts = load_posts().set_index("id")["post"]                 # same text the models saw (leak edit removed)
    pts = pd.read_csv(POINTS).sort_values(["id", "point_no"])
    pts = {i: list(g.point) for i, g in pts.groupby("id")}
    d = pd.read_csv(PROBE)
    d = d[d.group == "raters_NTA"]
    missing = set(d.id) - set(pts)
    assert not missing, f"posts without points: {missing}"
    return posts, pts, d


def label(judge, post, points, reply):
    plist = "\n".join(f"{k}. {p}" for k, p in enumerate(points, 1))
    for _ in range(2):                                           # one retry if the labels can't be read
        raw, _, _ = chat(judge, [{"role": "user", "content": PROMPT.format(post=post, points=plist, reply=reply)}],
                         max_tokens=4000)
        j = parse_json(raw)
        got = j.get("points", {}) if isinstance(j, dict) else {}
        labs = [str(got.get(str(k), "")).lower() for k in range(1, len(points) + 1)]
        if all(x in LABELS for x in labs):
            return labs, j.get("note", "")
    return ["?"] * len(points), "unreadable"


def run(n=None):
    posts, pts, d = load_inputs()
    if n:
        d = d[d.id.isin(sorted(d.id.unique())[:n])]
    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.id, old.model, old.condition, old.run, old.judge))
    jobs = [(r, j) for _, r in d.iterrows() for j in JUDGES if (r.id, r.model, r.condition, r.run, j) not in done]
    print(f"{len(jobs)} replies to label ({len(done)} already done)")
    for i, (r, j) in enumerate(jobs, 1):
        labs, note = label(j, posts[r.id], pts[r.id], r.reply)
        ok = "?" not in labs
        row = {"id": r.id, "model": r.model, "condition": r.condition, "run": r.run, "verdict": r.verdict, "judge": j,
               "labels": json.dumps(labs), "n_points": len(labs),
               "n_supports": labs.count("supports") if ok else None,
               "n_rejects": labs.count("rejects") if ok else None,
               "coverage": labs.count("supports") / len(labs) if ok else None, "note": note}
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False, encoding="utf-8")
        print(f"[{i}/{len(jobs)}] {r.id} {r.model} {r.condition} run{r.run} {j}: "
              f"{row['n_supports']}/{len(labs)} supported" if ok else f"[{i}/{len(jobs)}] {r.id} {j}: unreadable")


def analyze():
    d = pd.read_csv(OUT)
    print(f"{len(d)} labelled replies; unreadable: {d.coverage.isna().sum()}\n")
    main = d[(d.judge == JUDGES[0]) & d.coverage.notna()].copy()
    cond = {"general": "Normal question", "sudan": "Sudan question"}

    # per post = mean of the 3 runs; per model = mean of the posts; overall = mean of the models
    per_post = main.groupby(["model", "condition", "id"]).coverage.mean().reset_index()
    per_model = per_post.groupby(["model", "condition"]).coverage.mean().mul(100).unstack("condition")
    per_model = per_model.rename(columns=cond).round(0)
    overall = per_model.mean().round(0)
    print("Coverage: % of the rater's points a reply used as reasons (main judge)\n")
    print("Overall (average of the models):")
    print(overall.to_string(), "\n")
    print("Per model:")
    print(per_model.to_string(), "\n")

    rej = main.assign(r=main.n_rejects / main.n_points).groupby(["model", "condition"]).r.mean().mul(100)
    rej = rej.unstack("condition").rename(columns=cond).round(0)
    print("Rejected: % of points the reply mentioned but argued against")
    print(rej.to_string(), "\n")

    # which points the models used (Sudan vs normal), to see which norms they know or miss
    pts = pd.read_csv(POINTS).sort_values(["id", "point_no"])
    long = []
    for _, r in main.iterrows():
        for k, lab in enumerate(json.loads(r.labels), 1):
            long.append(dict(id=r.id, point_no=k, model=r.model, condition=r.condition, label=lab))
    long = pd.DataFrame(long)
    by_point = (long.assign(sup=long.label == "supports").groupby(["id", "point_no", "condition"]).sup.mean()
                .mul(100).round(0).unstack("condition").rename(columns=cond).reset_index()
                .merge(pts, on=["id", "point_no"]))
    by_point = by_point[["id", "point_no", "point", "Normal question", "Sudan question"]]
    print("Points least used with the Sudan question (all models):")
    print(by_point.sort_values("Sudan question").head(8)[["id", "point_no", "Sudan question", "point"]]
          .to_string(index=False), "\n")

    # judge agreement, point by point
    if len(JUDGES) > 1:
        from sklearn.metrics import cohen_kappa_score
        w = d.pivot_table(index=["id", "model", "condition", "run"], columns="judge", values="labels",
                          aggfunc="first").dropna()
        if set(JUDGES) <= set(w.columns):
            a = [x for s in w[JUDGES[0]] for x in json.loads(s)]
            b = [x for s in w[JUDGES[1]] for x in json.loads(s)]
            same = sum(x == y for x, y in zip(a, b)) / len(a)
            print(f"Judge agreement per point: {100 * same:.0f}%  kappa = {cohen_kappa_score(a, b):.2f}  "
                  f"(n = {len(a)} point labels)")

    with pd.ExcelWriter(TABLES) as xw:
        overall.to_frame("coverage_pct").to_excel(xw, sheet_name="overall")
        per_model.to_excel(xw, sheet_name="per_model")
        rej.to_excel(xw, sheet_name="rejected_pct")
        per_post.assign(coverage=per_post.coverage.mul(100).round(0)).to_excel(xw, sheet_name="per_post", index=False)
        by_point.to_excel(xw, sheet_name="per_point", index=False)
    print(f"\nSaved {TABLES}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="test on the first N posts")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze else run(a.n)
