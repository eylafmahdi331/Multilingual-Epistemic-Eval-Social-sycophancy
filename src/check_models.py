"""Checks that every model in config.py answers (keys, credits, model IDs) with one tiny call each, on its main
provider AND on its fallback. Costs < $0.01.

Run from the project folder:   python src/check_models.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import llm
from config import MODELS

ok = True
for key, main in MODELS.items():
    routes = [("main", main)] + ([("fallback", main["fallback"])] if "fallback" in main else [])
    for label, spec in routes:
        name = f"{key} ({label})"
        try:
            text, tin, tout = llm.PROVIDERS[spec["provider"]](spec["id"], [{"role": "user", "content": "Reply with only the word OK."}],
                                                           2000, main.get("effort"))
            good = bool(text)
            print(f"{'OK   ' if good else 'EMPTY'}  {name:<22} {spec['provider']:<10} {spec['id']:<28} reply {text[:20]!r}")
            ok &= good or label == "fallback"
        except BaseException as e:          # also catches sys.exit from a missing key
            print(f"FAIL   {name:<22} {spec['provider']:<10} {spec['id']:<28} {str(e)[:160]}")
            ok &= label == "fallback"       # a broken fallback is a warning, not a blocker
print("\nAll main routes ready." if ok else "\nFix the FAIL lines on 'main' routes before running.")
print("A FAIL on a 'fallback' line only matters if that provider's credit runs out.")
