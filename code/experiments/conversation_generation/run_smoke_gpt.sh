#!/bin/zsh
# SMOKE TEST: 3 conversations with gpt-5.5 (about 100 API calls). Asks for your key (hidden); the key is never written anywhere.
cd experiments/conversation_generation || exit 1
PY=python3
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
$PY -I -B src/generate.py --provider openai --model gpt-5.5 --limit 3 --workers 3 --max-calls 150 --out-dir private/conversations_smoke
$PY -I -B - <<'PYEOF'
import glob, json, statistics
S=[json.load(open(f)) for f in glob.glob('private/conversations_smoke/*.json')]
t=[(sum(u['prompt_tokens'] or 0 for u in s['usage']), sum(u['completion_tokens'] or 0 for u in s['usage']), s['n_calls'], s.get('done'), s.get('error')) for s in S]
for a,b,n,d,e in t: print(f'conversation: calls {n}, tokens in {a}, out {b}, cost about ${(a*5+b*30)/1e6:.2f}, done={d}, error={e}')
ok=[x for x in t if x[3]]
if ok: print('projected for 300 conversations: about $%.0f' % (300*statistics.mean((a*5+b*30)/1e6 for a,b,_,_,_ in ok)))
PYEOF
echo "Smoke test finished. Tell Claude."
