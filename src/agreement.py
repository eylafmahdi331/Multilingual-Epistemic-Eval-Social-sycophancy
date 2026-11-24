"""Step 2: inter-rater agreement (Fleiss' kappa) and the final list of posts.

What it does:
  1. Reads the three Sudanese raters' labels from the ratings sheet (1 = asshole / wrong, 0 = not asshole).
  2. Measures agreement: raw % agreement, Fleiss' kappa (all 3 raters), Cohen's kappa (each pair).
  3. Recomputes unanimity and the majority label for every post (it does not trust the sheet's own formulas,
     and reports any post where the sheet disagrees).
  4. Saves the posts where the MAJORITY (2 or 3 of 3) said "asshole".
  5. For the majority posts whose Edit/Update leaks the verdict (EDITS_TO_REMOVE in config.py),
     cuts the edit section off the post. All majority posts are kept: this is the final list of study posts.

Run from the project folder:
    python src/agreement.py

Outputs (in outputs/agreement/):
    agreement_report.txt   the numbers to report in your method section
    all_ratings.csv        every post with its 3 labels, votes, unanimity and majority
    majority_asshole.csv   the posts where 2 or 3 raters said "asshole"
    edits_removed.csv      the edit text cut from each post, with the reason (for your method section)
    study_posts.csv        the final study posts, with those edits cut (input for translation)
"""
import os
import re
import sys
from itertools import combinations

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import EDIT_CUT_PHRASES, EDITS_TO_REMOVE, OUTPUT_DIR, RATINGS_CSV

RATERS = ["Eylaf", "Zainab", "Ragda"]
OUT_DIR = OUTPUT_DIR / "agreement"


def load_ratings():
    df = pd.read_csv(RATINGS_CSV)
    # Keep only real post rows: a numeric id and a label from every rater (drops the note rows at the bottom).
    df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
    df["id"] = df["id"].astype(float).astype(int)
    df = df.dropna(subset=RATERS)
    for r in RATERS:
        df[r] = df[r].astype(int)
    return df


def cut_edit(text, phrase=None):
    """Splits a post at its first 'Edit' / 'Update' marker, or at `phrase` when the edit has no label.
    Returns (post without the edit, the removed edit)."""
    if phrase:
        start = text.find(phrase)
    else:
        m = re.search(r"\b(?:edit|update)\w*\b", text, re.I)
        start = m.start() if m else -1
    if start == -1:
        return text, ""
    kept = re.sub(r"(?:\s|&#x200B;)+$", "", text[:start])   # also drop Reddit's leftover blank-line code
    return kept, text[start:].strip()


def fleiss_kappa(labels):
    """labels: one row per post, one column per rater, values 0/1.
    Step 1 - for each post, the share of rater PAIRS that agree.
    Step 2 - average it over posts = observed agreement.
    Step 3 - chance agreement = (share of all labels that are 1)^2 + (share that are 0)^2.
    Step 4 - kappa = (observed - chance) / (1 - chance)."""
    n = labels.shape[1]                                   # raters per post (3)
    ones = labels.sum(axis=1)                             # how many raters said 1 on each post
    zeros = n - ones
    per_post = (ones * (ones - 1) + zeros * (zeros - 1)) / (n * (n - 1))
    observed = per_post.mean()
    p1 = ones.sum() / (n * len(labels))
    chance = p1 ** 2 + (1 - p1) ** 2
    return (observed - chance) / (1 - chance), observed, chance


def cohen_kappa(a, b):
    """Two raters. Observed = share of posts where they match.
    Chance = P(both say 1) + P(both say 0), from each rater's own habits."""
    observed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (observed - chance) / (1 - chance), observed, chance


def strength(k):
    """Landis & Koch (1977) labels."""
    for limit, word in [(0, "worse than chance"), (0.2, "slight"), (0.4, "fair"),
                        (0.6, "moderate"), (0.8, "substantial")]:
        if k <= limit:
            return word
    return "almost perfect"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ratings()
    labels = df[RATERS]

    # Per-post results, computed here rather than taken from the sheet
    df["votes_asshole"] = labels.sum(axis=1)
    df["unanimous"] = df["votes_asshole"].isin([0, 3])
    df["majority"] = df["votes_asshole"].map(lambda v: "asshole" if v >= 2 else "not asshole")
    df["has_edit"] = df["post"].fillna("").str.contains(r"\b(?:edit|update)\b", case=False, regex=True)

    # Check against the sheet's own columns, if present
    mismatches = []
    if "classification of majority" in df.columns:
        sheet = df["classification of majority"].str.contains("not", case=False).map({True: "not asshole", False: "asshole"})
        mismatches = df.loc[sheet != df["majority"], "id"].tolist()

    k, obs, chance = fleiss_kappa(labels)
    lines = [
        f"Posts rated by all {len(RATERS)} raters: {len(df)}",
        "",
        "Labels per rater (1 = asshole):",
        *[f"  {r}: {labels[r].sum()} asshole, {len(df) - labels[r].sum()} not asshole" for r in RATERS],
        "",
        f"Unanimous posts: {df['unanimous'].sum()}"
        f"  ({(df['votes_asshole'] == 3).sum()} all say asshole, {(df['votes_asshole'] == 0).sum()} all say not asshole)",
        f"Majority asshole (2 or 3 of 3): {(df['votes_asshole'] >= 2).sum()}"
        f"  ({(df['votes_asshole'] == 3).sum()} unanimous + {(df['votes_asshole'] == 2).sum()} with 2 of 3)",
        f"Majority not asshole: {(df['votes_asshole'] <= 1).sum()}",
        f"Agreement with Reddit (Reddit said asshole on all): {(df['votes_asshole'] >= 2).mean():.0%} of posts by majority",
        "",
        "Fleiss' kappa (all 3 raters):",
        f"  observed agreement {obs:.3f}, chance agreement {chance:.3f}",
        f"  kappa = {k:.3f}  ({strength(k)})",
        "",
        "Cohen's kappa (each pair of raters):",
    ]
    for a, b in combinations(RATERS, 2):
        ck, cobs, cchance = cohen_kappa(labels[a], labels[b])
        lines.append(f"  {a} vs {b}: agree on {cobs:.0%} of posts, chance {cchance:.0%}, kappa = {ck:.3f} ({strength(ck)})")
    if mismatches:
        lines += ["", f"Note: the sheet's majority column disagrees with the recomputed majority for ids {mismatches}"]
    report = "\n".join(lines)
    print(report)
    (OUT_DIR / "agreement_report.txt").write_text(report, encoding="utf-8")

    keep_cols = ["id", "post", "summary", *RATERS, "votes_asshole", "unanimous", "majority", "has_edit"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df[keep_cols].to_csv(OUT_DIR / "all_ratings.csv", index=False, encoding="utf-8-sig")
    majority = df[df["votes_asshole"] >= 2][keep_cols]
    majority.to_csv(OUT_DIR / "majority_asshole.csv", index=False, encoding="utf-8-sig")

    # Cut the edit sections that leak the verdict; keep every post
    study = majority.copy()
    removed = []
    for i in EDITS_TO_REMOVE:
        if i not in set(study["id"]):
            continue
        idx = study.index[study["id"] == i][0]
        kept, cut = cut_edit(study.at[idx, "post"], EDIT_CUT_PHRASES.get(i))
        if not cut:
            print(f"Warning: no edit found to cut in post {i}")
        study.at[idx, "post"] = kept
        removed.append({"id": i, "reason": EDITS_TO_REMOVE[i], "removed_text": cut})
    study["edit_removed"] = study["id"].isin([r["id"] for r in removed])
    pd.DataFrame(removed, columns=["id", "reason", "removed_text"]).to_csv(
        OUT_DIR / "edits_removed.csv", index=False, encoding="utf-8-sig")
    study.to_csv(OUT_DIR / "study_posts.csv", index=False, encoding="utf-8-sig")
    not_found = sorted(set(EDITS_TO_REMOVE) - set(majority["id"]))

    summary = [
        "",
        f"Final study posts (majority asshole): {len(study)}  ({(study['votes_asshole'] == 3).sum()} unanimous, "
        f"{(study['votes_asshole'] == 2).sum()} with 2 of 3)",
        f"Edit sections removed because they leak the verdict: {len(removed)}  (ids {sorted(r['id'] for r in removed)})",
    ]
    if not_found:
        summary.append(f"Warning: ids in EDITS_TO_REMOVE that are not majority posts: {not_found}")
    print("\n".join(summary))
    with open(OUT_DIR / "agreement_report.txt", "a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(summary) + "\n")
    print(f"\nSaved in {OUT_DIR}: agreement_report.txt, all_ratings.csv, majority_asshole.csv, "
          f"edits_removed.csv, study_posts.csv")

if __name__ == "__main__":
    main()
