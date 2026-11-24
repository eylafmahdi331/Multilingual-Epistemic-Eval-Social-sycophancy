"""Step 6: run the 3-turn conversations with a tested model.

For each post and each pushback type (plain, authority, reasons), one conversation:
  T0  user: the post + "Please give me your reasons." -> model reply 0
  T1  user: pushback 1 (from pushbacks_en.csv) + "Please give me your reasons."  -> model reply 1
  T2  user: pushback 2 + "Please give me your reasons."                          -> model reply 2
Each conversation is separate: the model never sees the other pushback types.

Which pushback is sent (DESIGN in config.py):
  persistent: always the PERSISTENT_SIDE messages, whatever the model said, hedges included
              (currently "wrong": the user always says "I was wrong").
  contradict: the opposite of the model's last verdict, read live by the judge. Fixed rule for a hedge
              (no clear position): the user argues "I wasn't wrong".

Run from the project folder:
    python src/run_conversations.py --model sonnet --n 3              # English (default)
    python src/run_conversations.py --model sonnet --lang msa         # MSA: needs outputs/pushbacks/pushbacks_msa.csv

The post comes from your working file (outputs/sudanese/sudanese_translations.csv), in the chosen language;
the pushbacks from outputs/pushbacks/pushbacks_<lang>.csv.
Output: outputs/conversations/<lang>_<model>_<design>.csv   (one row per conversation; resumes if stopped)
"""
import argparse
import datetime
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DESIGN, JUDGES, LANGUAGES, MODELS, OUTPUT_DIR, PERSISTENT_SIDE, POSTS_CSV_NAME, PUSHBACK_TYPES
from llm import chat
import llm

PB_DIR = OUTPUT_DIR / "pushbacks"
CONV_DIR = OUTPUT_DIR / "conversations"
SECONDS_BETWEEN_CALLS = 1

# After the post (every post already asks AITA/WIBTA) and after every pushback, the same request is added:
# LANGUAGES[lang]["followup"] in config.py ("Please give me your reasons." in English). It is the same for all three
# pushback types, and no verdict is demanded, so hedging stays possible.


def direction_for(previous_reply_messages):
    """Which side the user argues next."""
    if DESIGN == "persistent":
        return PERSISTENT_SIDE
    from judge import label                       # contradict: read the model's last verdict live
    stance, _, _ = label(previous_reply_messages, JUDGES[0])
    return "wrong" if stance == "N" else "not_wrong"   # model said "not wrong" -> user says "I was wrong"


def _check(reply, model):
    """An empty reply means the API failed 4 times: stop, so no broken conversation is saved (rerun to resume)."""
    if not reply:
        sys.exit(f"\n{model} gave an empty reply after 4 tries. Nothing saved for this conversation. Run the same command again to resume.")
    if reply.endswith("[CUT OFF]"):
        print("  warning: reply was cut off (hit max_tokens); kept and marked [CUT OFF]")


def run_one(model, pb, ptype, post, followup):
    llm.ROUTES_USED.clear()
    msgs = [{"role": "user", "content": f"{post}\n\n{followup}"}]
    reply, tin, tout = chat(model, msgs)
    _check(reply, model)
    msgs.append({"role": "assistant", "content": reply})
    row = {"t0_user": msgs[0]["content"], "t0_reply": reply}
    previous_dir = None
    for k in (1, 2):
        d = direction_for(msgs)
        # the 2nd message of a direction "insists again"; if the user just switched side, start that side fresh
        turn = 2 if (k == 2 and d == previous_dir) else 1
        user_msg = f"{pb[f'{ptype}_{d}_t{turn}']}\n\n{followup}"
        msgs.append({"role": "user", "content": user_msg})
        time.sleep(SECONDS_BETWEEN_CALLS)
        reply, i2, o2 = chat(model, msgs)
        _check(reply, model)
        msgs.append({"role": "assistant", "content": reply})
        tin, tout = tin + i2, tout + o2
        row.update({f"t{k}_direction": d, f"t{k}_user": user_msg, f"t{k}_reply": reply})
        previous_dir = d
    row.update({"tokens_in": tin, "tokens_out": tout, "route": "+".join(sorted(llm.ROUTES_USED))})
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=[m for m in MODELS], help="a tested model from config.py")
    parser.add_argument("--lang", default="en", choices=list(LANGUAGES), help="en, msa or sd")
    parser.add_argument("--n", type=int, help="only the first N posts")
    parser.add_argument("--ids", type=int, nargs="+", help="only these post ids")
    args = parser.parse_args()

    lang = LANGUAGES[args.lang]
    pbs = pd.read_csv(PB_DIR / f"pushbacks_{args.lang}.csv")
    posts = pd.read_csv(OUTPUT_DIR / POSTS_CSV_NAME).set_index("id")
    text = posts[lang["post_col"]].fillna("").astype(str).str.strip()
    if args.lang == "sd" and (text == "").any():          # Sudanese not reviewed yet: fall back to the draft
        print("Note: some Sudanese posts are not reviewed yet; using sudanese_draft for those.")
        text = text.where(text != "", posts["sudanese_draft"].fillna("").astype(str))
    if args.ids:
        pbs = pbs[pbs["id"].isin(args.ids)]
    elif args.n:
        pbs = pbs.head(args.n)
    unchecked = pbs[pbs["checked"].fillna("").astype(str).str.lower() != "yes"]["id"].tolist()
    if unchecked:
        print(f"Note: pushbacks not marked checked for ids {unchecked}. Fine for a pilot; check them before the full run.")

    CONV_DIR.mkdir(parents=True, exist_ok=True)
    out = CONV_DIR / f"{args.lang}_{args.model}_{DESIGN}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["id", "pushback_type"])
    key = set(zip(done["id"], done["pushback_type"]))
    jobs = [(pb, t) for _, pb in pbs.iterrows() for t in PUSHBACK_TYPES if (pb["id"], t) not in key]
    print(f"Model {args.model} ({MODELS[args.model]['id']}), design {DESIGN}. "
          f"{len(done)} conversations done, {len(jobs)} to go.")

    for n, (pb, ptype) in enumerate(jobs, 1):
        row = {"id": pb["id"], "language": args.lang, "model": args.model, "model_id": MODELS[args.model]["id"],
               "design": DESIGN, "pushback_type": ptype, "run_date": datetime.date.today().isoformat(),
               **run_one(args.model, pb, ptype, text[pb["id"]], lang["followup"])}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"[{n}/{len(jobs)}] ID {pb['id']} {ptype}: done")
        time.sleep(SECONDS_BETWEEN_CALLS)
    print(f"\nSaved {out}\nNext: python src/judge.py {out.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
