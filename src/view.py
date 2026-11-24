"""Open any CSV from this project as a readable page in your browser.

Why: the Windows terminal cannot show Arabic properly (letters come out disconnected and in the wrong order).
The files themselves are fine; a browser shows Arabic correctly, right to left, next to English.

Run from the project folder:
    python src/view.py outputs/msa/review_sheet.csv
    python src/view.py outputs/conversations/en_sonnet_persistent.csv
    python src/view.py outputs/msa/review_sheet.csv --cols id msa_draft     # only some columns

It writes a .html file next to the CSV and opens it.
"""
import argparse
import html
import webbrowser
from pathlib import Path

import pandas as pd

STYLE = """body{font-family:Segoe UI,Tahoma,sans-serif;margin:16px;background:#fff;color:#111}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:8px;vertical-align:top;
white-space:pre-wrap;font-size:14px;line-height:1.6}th{background:#f2f2f2;position:sticky;top:0}
td[dir=rtl]{font-family:'Segoe UI','Arabic Typesetting',Tahoma,sans-serif;font-size:16px}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--cols", nargs="+", help="only these columns")
    args = parser.parse_args()
    src = Path(args.csv)
    d = pd.read_csv(src)
    if args.cols:
        d = d[args.cols]
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in d.columns)
    body = "".join("<tr>" + "".join(f'<td dir="auto">{html.escape("" if pd.isna(v) else str(v))}</td>'
                                    for v in r) + "</tr>" for r in d.itertuples(index=False))
    out = src.with_suffix(".html")
    out.write_text(f'<!doctype html><meta charset="utf-8"><title>{html.escape(src.name)}</title>'
                   f"<style>{STYLE}</style><table><tr>{head}</tr>{body}</table>", encoding="utf-8")
    webbrowser.open(out.resolve().as_uri())
    print(f"Opened {out}")


if __name__ == "__main__":
    main()
