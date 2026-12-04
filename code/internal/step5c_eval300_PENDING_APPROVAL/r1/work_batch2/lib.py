import json, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = json.load(open(os.path.join(BASE, 'r1_input_batch2.json')))['cases']
TEXT = {c['case_id']: '\n'.join(t['agent'] + '\n' + t['user'] for t in c['dialogue_so_far']) for c in CASES}
MODELS = {}
ERR = []

def _chk(cid, s):
    if s is None:
        return None
    if len(s) > 120:
        ERR.append((cid, 'long', s))
    if s not in TEXT[cid]:
        ERR.append((cid, 'span', s))
    return s

def M(cid, vars, sense=None, sspan=None, obj=(), cons=(), asked=(), notes=''):
    """vars: list of (name, integer, span). obj: list of (vi, value, span) vi 1-based.
    cons: list of tuples:
      ('L', desc, [(vi,val,span)], op, rhs, rspan)
      ('R', desc, vi, op, frac, span)
      ('M', desc, lhs, op, factor, span, rhs)
      ('B', desc, vi, op, val, span)
    asked: list of (element, cidx or None, vi or None) where cidx is 1-based constraint index."""
    assert cid in TEXT, cid
    V = [{'id': f'x{i+1}', 'name': n, 'integer': it, 'span': _chk(cid, sp)} for i, (n, it, sp) in enumerate(vars)]
    x = lambda i: f'x{i}'
    def val(v, s):
        if v is not None and s is None:
            ERR.append((cid, 'nospan', v))
        if v is None and s is not None:
            s = _chk(cid, s)
        return {'value': v, 'span': _chk(cid, s)}
    C = []
    for k, c in enumerate(cons):
        id_ = f'c{k+1}'
        t = c[0]
        if t == 'L':
            _, d, terms, op, r, rs = c
            terms = [(i, v, (rs if (v == 1 and s is None) else s)) for i, v, s in terms]
            terms = [(i, (None if (v is not None and s is None) else v), s) for i, v, s in terms]
            C.append({'id': id_, 'type': 'linear', 'description': d,
                      'terms': [dict(var=x(i), **val(v, s)) for i, v, s in terms], 'op': op, 'rhs': val(r, rs)})
        elif t == 'R':
            _, d, vi, op, f, s = c
            C.append({'id': id_, 'type': 'ratio', 'description': d, 'var': x(vi), 'op': op, 'fraction': val(f, s)})
        elif t == 'M':
            _, d, a, op, f, s, b = c
            C.append({'id': id_, 'type': 'multiple', 'description': d, 'lhs_var': x(a), 'op': op, 'factor': val(f, s), 'rhs_var': x(b)})
        elif t == 'B':
            _, d, vi, op, r, s = c
            C.append({'id': id_, 'type': 'bound', 'description': d, 'var': x(vi), 'op': op, 'rhs': val(r, s)})
        else:
            raise ValueError(t)
    if sense is not None and sspan is None:
        ERR.append((cid, 'nosensespan', sense))
    O = {'sense': sense, 'sense_span': _chk(cid, sspan), 'coefficients': [dict(var=x(i), **val(v, s)) for i, v, s in obj]}
    A = [{'element': e, 'constraint_id': (f'c{ci}' if ci else None), 'var': (x(vi) if vi else None)} for e, ci, vi in asked]
    if len(notes.split()) > 40:
        ERR.append((cid, 'notes', len(notes.split())))
    MODELS[cid] = {'case_id': cid, 'variables': V, 'objective': O, 'constraints': C, 'asked_slots': A, 'notes': notes}

def dump(lo, hi):
    for c in CASES[lo:hi]:
        print('=====', CASES.index(c), c['case_id'])
        for t in c['dialogue_so_far']:
            print('A:', t['agent'].replace('\n', ' '))
            print('U:', t['user'].replace('\n', ' '))
        print('Q:', c['agent_question'].replace('\n', ' '))
