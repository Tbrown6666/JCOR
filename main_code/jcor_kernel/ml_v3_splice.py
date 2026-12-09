"""Transactional LUT splice with production normalization and physical counting.

Migrated linear topology ordering matches production boundary/function checks.
Only the V3 controller may commit the returned trial host after whole-host CEC.
"""
from collections import defaultdict
import heapq
from . import lut_mffw as lm

def ordered_fast(inputs,gates):
 by={g.name:g for g in gates};assert len(by)==len(gates), 'duplicate driver'
 positions={g.name:i for i,g in enumerate(gates)};degree={};fans=defaultdict(list);ready=[];pi=set(inputs)
 for g in gates:
  deps=set(g.fanins)-pi;assert deps<=by.keys();degree[g.name]=len(deps)
  for f in deps:fans[f].append(g.name)
  if not deps:heapq.heappush(ready,(positions[g.name],g.name))
 out=[]
 while ready:
  _,name=heapq.heappop(ready);out.append(by[name])
  for c in fans[name]:
   degree[c]-=1
   if degree[c]==0:heapq.heappush(ready,(positions[c],c))
 assert len(out)==len(gates),'cycle'
 return out


def splice_fast(host,w,candidate,care):
 candidate=lm.normalize(candidate)
 # Same interface/function checks as production splice. Linear topological
 # sorting prevents deep hosts from repeatedly scanning deferred consumers.
 got=lm.evaluate(candidate);want=lm.evaluate(lm.local_network(host,w))
 if candidate.inputs!=list(w.leaves) or candidate.outputs!=list(w.roots):raise ValueError('ordered boundary mismatch')
 if any((got[o]^want[o])&care for o in want):raise ValueError('local care violation')
 occupied=set(host.inputs)|set(host.outputs)|{g.name for g in host.gates};rename={n:n for n in candidate.inputs}
 for i,g in enumerate(candidate.gates):
  name=f'__record_{i}'
  while name in occupied:name+='_'
  occupied.add(name);rename[g.name]=name
 added=[lm.Gate(rename[g.name],tuple(rename[f] for f in g.fanins),g.truth) for g in candidate.gates]
 added.extend(lm.Gate(o,(rename[o],),'01') for o in w.roots)
 gates=[g for g in host.gates if g.name not in w.members]+added
 raw=lm.Network(host.inputs[:],host.outputs[:],ordered_fast(host.inputs,gates)).validate()
 assert raw.cost==host.cost-w.old_luts+candidate.cost
 return lm.normalize(raw)


