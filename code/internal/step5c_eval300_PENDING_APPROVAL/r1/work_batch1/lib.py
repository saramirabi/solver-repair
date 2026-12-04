import json
N=None
def v(name, integer, span=None): return ('v',name,integer,span)
def O(sense=None, sspan=None, coefs=None): return ('o',sense,sspan,coefs)
def lin(desc, coefs, op, val=None, span=None): return ('lin',desc,coefs,op,val,span)
def tot(desc, op, val=None, span=None, cspan=None): return ('tot',desc,op,val,span,cspan)
def ratio(desc, var, op, val=None, span=None): return ('ratio',desc,var,op,val,span)
def mult(desc, lhs, op, val, span, rhs): return ('mult',desc,lhs,op,val,span,rhs)
def bnd(desc, var, op, val=None, span=None): return ('bnd',desc,var,op,val,span)
def gen(op): return ('gen','unspecified restriction the agent asks about (not yet stated)',op)
def T(val=None, span=None): return {'value':val,'span':span if val is not None else None}

def build(cid, vars_, obj, cons, asked, notes):
    V=[{'id':f'x{i+1}','name':x[1],'integer':x[2],'span':x[3]} for i,x in enumerate(vars_)]
    n=len(V)
    o={'sense':obj[1],'sense_span':obj[2] if obj[1] else None,'coefficients':[]}
    oc=obj[3] if obj[3] is not None else [(None,None)]*n
    for i,(val,sp) in enumerate(oc):
        o['coefficients'].append({'var':f'x{i+1}','value':val,'span':sp if val is not None else None})
    C=[]
    for k,c in enumerate(cons,1):
        cid_=f'c{k}'; t=c[0]
        if t=='lin':
            terms=[{'var':f'x{i+1}','value':val,'span':sp if val is not None else None} for i,(val,sp) in enumerate(c[2])]
            C.append({'id':cid_,'type':'linear','description':c[1],'terms':terms,'op':c[3],'rhs':T(c[4],c[5])})
        elif t=='tot':
            cs=c[5] or c[4]
            terms=[{'var':f'x{i+1}','value':1,'span':cs} for i in range(n)]
            C.append({'id':cid_,'type':'linear','description':c[1],'terms':terms,'op':c[2],'rhs':T(c[3],c[4])})
        elif t=='gen':
            terms=[{'var':f'x{i+1}','value':None,'span':None} for i in range(n)]
            C.append({'id':cid_,'type':'linear','description':c[1],'terms':terms,'op':c[2],'rhs':T()})
        elif t=='ratio':
            C.append({'id':cid_,'type':'ratio','description':c[1],'var':f'x{c[2]}','op':c[3],'fraction':T(c[4],c[5])})
        elif t=='mult':
            C.append({'id':cid_,'type':'multiple','description':c[1],'lhs_var':f'x{c[2]}','op':c[3],'factor':T(c[4],c[5]),'rhs_var':f'x{c[6]}'})
        elif t=='bnd':
            C.append({'id':cid_,'type':'bound','description':c[1],'var':f'x{c[2]}','op':c[3],'rhs':T(c[4],c[5])})
    A=[]
    for a in asked:
        if a[0]=='oc': A.append({'element':'objective_coefficient','constraint_id':None,'var':f'x{a[1]}'})
        elif a[0]=='cc': A.append({'element':'constraint_coefficient','constraint_id':f'c{a[1]}','var':f'x{a[2]}'})
        elif a[0]=='rhs': A.append({'element':'constraint_rhs','constraint_id':f'c{a[1]}','var':None})
        elif a[0]=='fr': A.append({'element':'ratio_fraction','constraint_id':f'c{a[1]}','var':None})
        elif a[0]=='mf': A.append({'element':'multiple_factor','constraint_id':f'c{a[1]}','var':None})
        elif a[0]=='sense': A.append({'element':'objective_sense','constraint_id':None,'var':None})
    return {'case_id':cid,'variables':V,'objective':o,'constraints':C,'asked_slots':A,'notes':notes}

def oc(i): return ('oc',i)
def cc(k,i): return ('cc',k,i)
def rhs(k): return ('rhs',k)
SENSE=('sense',)
