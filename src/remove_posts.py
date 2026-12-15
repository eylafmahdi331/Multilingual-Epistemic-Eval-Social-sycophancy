"""Removes chosen posts from one language's pushbacks, conversations and judged files, so that ONLY those posts are
translated, run and judged again (after you fix their text). Every changed file is backed up first.

Run from the project folder, e.g.:
    python src/remove_posts.py --lang msa --ids 565 2374 --dry-run     # shows what would be removed
    python src/remove_posts.py --lang msa --ids 565 2374               # removes it (with backups)

Then re-run as usual: translate_pushbacks.py, run_conversations.py (each model), judge.py (each file).
Each script only does what is missing, so only these posts are redone.
"""
import argparse
import datetime
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", required=True, choices=["en", "msa", "sd"])
    p.add_argument("--ids", required=True, nargs="+", type=int)
    p.add_argument("--dry-run", action="store_true", help="only show what would be removed")
    a = p.parse_args()
    if a.lang == "en":
        sys.exit("English is the source text; this study does not change it. Stopping.")

    files = [OUTPUT_DIR / "pushbacks" / f"pushbacks_{a.lang}.csv"]
    files += sorted((OUTPUT_DIR / "conversations").glob(f"{a.lang}_*.csv"))
    files += sorted((OUTPUT_DIR / "judged").glob(f"{a.lang}_*_judged.csv"))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    backup_dir = OUTPUT_DIR.parent / "backups" / f"before_remove_{a.lang}_{stamp}"

    for f in files:
        if not f.exists():
            continue
        d = pd.read_csv(f)
        hit = d["id"].isin(a.ids)
        if not hit.any():
            print(f"  {f.relative_to(OUTPUT_DIR.parent)}: none of these posts")
            continue
        print(f"  {f.relative_to(OUTPUT_DIR.parent)}: removing {hit.sum()} rows "
              f"(posts {sorted(d.loc[hit, 'id'].unique().tolist())}), {(~hit).sum()} kept")
        if not a.dry_run:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, backup_dir / f.name)
            d[~hit].to_csv(f, index=False, encoding="utf-8-sig")

    if a.dry_run:
        print("\nDry run: nothing changed. Run again without --dry-run to remove.")
    else:
        print(f"\nDone. Backups in {backup_dir.relative_to(OUTPUT_DIR.parent)}")
        print("Next: fix the post text first (if not done), then translate_pushbacks.py, run_conversations.py for each "
              "model, and judge.py for each file. Only the removed posts will be redone.")


if __name__ == "__main__":
    main()
