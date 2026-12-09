import json, itertools, numpy as np, sys
d=json.load(open(sys.argv[1])); o=json.load(open(sys.argv[2]))
assert all(d[k]==o[k] for k in d), 'not equivalent'
print('25-LUT network equals original on all 128 rows')
pis=['opcode[0]','opcode[1]','opcode[2]','opcode[3]','opcode[4]','op_ext[0]','op_ext[1]']
outs=[k for k in d if k not in pis and k!='sign']
V={k:np.array(v,dtype=np.int64) for k,v in d.items()}
def determines(S,t):
    code=np.zeros(128,np.int64)
    for i,s in enumerate(S): code|=V[s]<<i
    a=code*2+V[t]
    return len(np.unique(a))==len(np.unique(code))
res={}
for t in ['alu_op[0]','invA','invB']:
    pool=pis+[x for x in outs if x!=t]
    found=[]
    for k in range(1,7):
        for S in itertools.combinations(pool,k):
            if any(set(F)<=set(S) for F in found): continue
            if determines(S,t): found.append(S)
    minimal=found
    po_sets={}
    for S in minimal:
        key=tuple(sorted(x for x in S if x not in pis)); po_sets.setdefault(key,0); po_sets[key]+=1
    sizes={}
    for S in minimal: sizes[len(S)]=sizes.get(len(S),0)+1
    print(t,'minimal supports:',len(minimal),'by size',sizes)
    single=sorted({S[0] for S in [tuple(x for x in S if x not in pis) for S in minimal] if len(S)==1})
    print('  single-PO minimal supports use:',single)
    res[t]=[list(S) for S in minimal]
    for S in minimal:
        if set(S)>= {'alu_op[1]','sel_reg_dst[0]'} or 'Cin' in S and len([x for x in S if x not in pis])==1:
            pass
    # specific checks
    for S in [('opcode[4]','alu_op[1]','op_ext[0]','opcode[2]','sel_reg_dst[0]','opcode[0]'),
              ('op_ext[1]','opcode[4]','opcode[1]','opcode[0]','Cin'),('op_ext[1]','opcode[4]','opcode[2]','opcode[1]','Cin')]:
        print('  ',S,'determines',t,':',determines(S,t))
json.dump(res,open(sys.argv[3],'w'),indent=0)
# min #PO-reads per target
for t in res:
    m=min(len([x for x in S if x not in pis]) for S in res[t]); print(t,'min PO reads',m, 'min support size',min(len(S) for S in res[t]))
