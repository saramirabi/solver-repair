import sys,random
sys.path.insert(0,'internal/step5c_task6_independent_evaluation')
sys.argv=['x']
import t5_evaluate as T
EV=T.EV
rows,_=T.join()
S=[r for r in rows if r["category"]!="MULTI_PARAMETER"]; M=[r for r in rows if r["category"]=="MULTI_PARAMETER"]
def D(R,p):
    d=EV.discrimination_scores(R,p); return sum(d.values())/len(d), len(d)
for p in T.POLS:
    print(p, "strict %.3f n=%d"%D(S,p), "all %.3f n=%d"%D(rows,p), "multi %.3f n=%d"%D(M,p))
def diff(R,a,b,B=10000,seed=2027):
    da=EV.discrimination_scores(R,a); db=EV.discrimination_scores(R,b); ks=sorted(da); x=[da[k]-db[k] for k in ks]
    m=sum(x)/len(x); rnd=random.Random(seed); bs=sorted(sum(rnd.choice(x) for _ in x)/len(x) for _ in range(B))
    pos=sum(v>0 for v in x); neg=sum(v<0 for v in x)
    from math import comb
    n=pos+neg; k=min(pos,neg); pv=min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
    return round(m,3), round(bs[int(.025*B)],3), round(bs[int(.975*B)-1],3), pos,neg, round(pv,3)
print("H1 all", diff(rows,"B6-E-v2","B2")); print("H1 strict", diff(S,"B6-E-v2","B2"))
print("judge vs v2 all", diff(rows,"CLAUDE","B6-E-v2"))
