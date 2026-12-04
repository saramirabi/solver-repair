#!/usr/bin/env python3
"""Token usage and estimated cost from the checkpoints (prices are third-party reports, unverified: $5/M input, $30/M output)."""
import glob, json, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
import os
IN, OUT = float(os.environ.get("IN_PRICE", 5.0)), float(os.environ.get("OUT_PRICE", 30.0))   # $ per million tokens (set to your model's prices)
import sys
D = sys.argv[1] if len(sys.argv) > 1 else "conversations_raw"
S = [json.load(open(f)) for f in glob.glob(str(HERE / "private" / D / "*.json"))]
done = [s for s in S if s.get("done")]
def tot(s):
    return sum(u["prompt_tokens"] or 0 for u in s["usage"]), sum(u["completion_tokens"] or 0 for u in s["usage"])
if not S:
    print("no conversations yet")
else:
    t = [tot(s) for s in S]; cost = [(a * IN + b * OUT) / 1e6 for a, b in t]
    d = [(tot(s), s["n_calls"]) for s in done]
    print(f"checkpoints {len(S)} | completed {len(done)} | calls {sum(s['n_calls'] for s in S)} | tokens in {sum(a for a,_ in t)} out {sum(b for _,b in t)} | spent about ${sum(cost):.2f}")
    if done:
        c = [(a * IN + b * OUT) / 1e6 for (a, b), _ in d]
        print(f"per completed conversation: mean ${statistics.mean(c):.2f} (min {min(c):.2f}, max {max(c):.2f}), mean calls {statistics.mean(n for _, n in d):.1f}")
        print(f"projected for 300 conversations: about ${300 * statistics.mean(c):.0f}")
