import json
D=json.load(open('internal/step5c_eval300_PENDING_APPROVAL/r1/r1_input_batch3.json'))['cases']
TEXT={}
for c in D:
    TEXT[c['case_id']]='\n'.join(str(t.get('agent'))+'\n'+str(t.get('user')) for t in c['dialogue_so_far'])
ORDER=[c['case_id'] for c in D]
OUT={}
ERR=[]
class Case:
    def __init__(s,idx):
        s.cid=ORDER[idx]; s.vars=[]; s.obj={"sense":None,"sense_span":None,"coefficients":[]}; s.cons=[]; s.slots=[]; s.notes=""
    def chk(s,span):
        if span is not None:
            if span not in TEXT[s.cid]: ERR.append((s.cid,span))
            if len(span)>120: ERR.append((s.cid,'LONG',span))
        return span
    def v(s,name,integer,span=None):
        i='x%d'%(len(s.vars)+1); s.vars.append({"id":i,"name":name,"integer":integer,"span":s.chk(span)}); return s
    def sense(s,sense,span):
        s.obj["sense"]=sense; s.obj["sense_span"]=s.chk(span); return s
    def oc(s,*vals):
        # vals: list of (value,span) aligned with vars
        s.obj["coefficients"]=[{"var":s.vars[k]["id"],"value":vs[0],"span":s.chk(vs[1]) if vs[0] is not None else None} for k,vs in enumerate(vals) if vs!='skip']
        return s
    def _id(s): return 'c%d'%(len(s.cons)+1)
    def lin(s,desc,terms,op,rhs=None,rspan=None):
        # terms list of (value,span) aligned to vars, or None for all null
        if terms is None: terms=[(None,None)]*len(s.vars)
        if isinstance(terms,str): terms=[(1,terms)]*len(s.vars)
        t=[{"var":s.vars[k]["id"],"value":vs[0],"span":s.chk(vs[1]) if vs[0] is not None else None} for k,vs in enumerate(terms) if vs!='skip']
        s.cons.append({"id":s._id(),"type":"linear","description":desc,"terms":t,"op":op,"rhs":{"value":rhs,"span":s.chk(rspan) if rhs is not None else None}}); return s
    def ratio(s,desc,var,op,val=None,span=None):
        s.cons.append({"id":s._id(),"type":"ratio","description":desc,"var":var,"op":op,"fraction":{"value":val,"span":s.chk(span) if val is not None else None}}); return s
    def mult(s,desc,lhs,op,val,span,rhs):
        s.cons.append({"id":s._id(),"type":"multiple","description":desc,"lhs_var":lhs,"op":op,"factor":{"value":val,"span":s.chk(span) if val is not None else None},"rhs_var":rhs}); return s
    def bound(s,desc,var,op,val=None,span=None):
        s.cons.append({"id":s._id(),"type":"bound","description":desc,"var":var,"op":op,"rhs":{"value":val,"span":s.chk(span) if val is not None else None}}); return s
    def ask(s,*sl):
        for x in sl:
            e,c,v=(list(x)+[None,None])[:3]
            s.slots.append({"element":e,"constraint_id":c,"var":v})
        return s
    def note(s,n): s.notes=n; return s
    def rec(s):
        if len(s.notes.split())>40: ERR.append((s.cid,'NOTE'))
        OUT[s.cid]={"case_id":s.cid,"variables":s.vars,"objective":s.obj,"constraints":s.cons,"asked_slots":s.slots,"notes":s.notes}
C=lambda i:Case(i)
def write():
    import glob
    path='internal/step5c_eval300_PENDING_APPROVAL/r1/r1_models_batch3.jsonl'
    with open(path,'w') as f:
        for cid in ORDER:
            if cid in OUT: f.write(json.dumps(OUT[cid],ensure_ascii=False)+'\n')
    print('written',len(OUT),'errors',ERR)
