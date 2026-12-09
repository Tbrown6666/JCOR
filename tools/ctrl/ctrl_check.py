import sys, itertools, json
import numpy as np
def parse(path):
    lines=open(path).read().replace('\\\n',' ').splitlines()
    ins=outs=None; gates=[]; cur=None
    for l in lines:
        l=l.split('#')[0].strip()
        if not l: continue
        if l.startswith('.inputs'): ins=l.split()[1:]
        elif l.startswith('.outputs'): outs=l.split()[1:]
        elif l.startswith('.names'):
            t=l.split()[1:]; cur=[t[:-1],t[-1],[]]; gates.append(cur)
        elif l.startswith('.'): cur=None
        elif cur is not None:
            p=l.split()
            if len(p)==1: cur[2].append(('',p[0]))
            else: cur[2].append((p[0],p[1]))
    return ins,outs,gates
def sim(ins,gates):
    n=len(ins); R=1<<n
    rows=np.arange(R)
    val={x:((rows>>(n-1-i))&1).astype(bool) for i,x in enumerate(ins)}  # opcode[0] is MSB
    for fi,o,cubes in gates:
        on=np.zeros(R,bool); 
        polarity='1'
        for c,v in cubes:
            polarity=v
            m=np.ones(R,bool)
            for ch,f in zip(c,fi):
                if ch=='1': m&=val[f]
                elif ch=='0': m&=~val[f]
            on|=m
        val[o]=on if polarity=='1' else ~on
        if not cubes: val[o]=np.zeros(R,bool)
    return val
def support(v,ins,val):
    n=len(ins); s=[]
    for i,x in enumerate(ins):
        b=1<<(n-1-i); idx=np.arange(1<<n)
        if np.any(v[idx]!=v[idx^b]): s.append(x)
    return s
path=sys.argv[1]
ins,outs,gates=parse(path); val=sim(ins,gates)
lut={o for fi,o,c in gates if len(fi)>=1}
print('PIs',len(ins),'POs',len(outs),'gates',len(gates))
funcs={}
for o in outs:
    v=val[o]; key=v.tobytes()
    kind='const' if (v.all() or (~v).all()) else None
    for x in ins:
        if np.array_equal(v,val[x]): kind='pi:'+x
        if np.array_equal(v,~val[x]): kind='negpi:'+x
    funcs.setdefault(key,[]).append(o)
    print(f"{o:16s} supp={len(support(v,ins,val))} {kind or ''} ones={int(v.sum())}")
nontriv=[k for k,os in funcs.items() if not (np.frombuffer(k,bool).all() or not np.frombuffer(k,bool).any()) and not any(np.array_equal(np.frombuffer(k,bool),val[x]) for x in ins)]
print('distinct PO functions',len(funcs),'nontrivial (non-const, non positive PI)',len(nontriv))
# internal LUTs
internal=[o for fi,o,c in gates if o not in outs and len(fi)>0]
print('internal non-PO gates',internal)
for fi,o,c in gates:
    pofi=[f for f in fi if f in outs]
    if pofi: print('PO-reading gate',o,'fanins',fi,'PO fanins',pofi)
json.dump({o:[int(b) for b in val[o]] for o in outs+ins},open(sys.argv[2],'w'))
