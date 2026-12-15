"""Lists every OpenRouter provider for a model: precision (quantization), max output, and whether it accepts
the settings we need. Public information: no API key needed.

    python src/check_providers.py                       # Qwen3.6 35B A3B
    python src/check_providers.py qwen/qwen3.6-35b-a3b
"""
import json
import sys
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen/qwen3.6-35b-a3b"
NEEDED = ["temperature", "top_p", "top_k", "presence_penalty", "reasoning"]

url = f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints"
with urllib.request.urlopen(url, timeout=60) as r:
    endpoints = json.loads(r.read().decode("utf-8"))["data"]["endpoints"]

print(f"{MODEL}: {len(endpoints)} providers\n")
print(f"{'provider':<28}{'slug':<28}{'precision':<11}{'max out':>9}  {'uptime':>7}  missing settings")
for e in sorted(endpoints, key=lambda e: -(e.get("uptime_last_30m") or 0)):
    missing = [p for p in NEEDED if p not in (e.get("supported_parameters") or [])]
    up = e.get("uptime_last_30m")
    print(f"{e.get('provider_name', ''):<28}{e.get('tag', ''):<28}{str(e.get('quantization')):<11}"
          f"{str(e.get('max_completion_tokens')):>9}  {(f'{up:.1f}%' if up is not None else '-'):>7}  "
          f"{', '.join(missing) if missing else 'none (all accepted)'}")
