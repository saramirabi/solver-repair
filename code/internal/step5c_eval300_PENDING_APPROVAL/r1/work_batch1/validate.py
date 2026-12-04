import json,sys,importlib
sys.path.insert(0,'.')
d={c['case_id']:c for c in json.load(open('../r1_input_batch1.json'))['cases']}
def spans(o,acc):
    if isinstance(o,dict):
        for k,v in o.items():
            if k in('span','sense_span') and v is not None: acc.append(v)
            else: spans(v,acc)
    elif isinstance(o,list):
        for x in o: spans(x,acc)
allc=[]
for m in sys.argv[1:]:
    allc+=importlib.import_module(m).CASES
bad=0
for c in allc:
    txt='\n'.join(t['agent']+'\n'+t['user'] for t in d[c['case_id']]['dialogue_so_far'])
    acc=[];spans(c,acc)
    for s in acc:
        if s not in txt or len(s)>120: print(c['case_id'],'BAD',len(s),repr(s));bad+=1
print(len(allc),'cases',bad,'bad')
