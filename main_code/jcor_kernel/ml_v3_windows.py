"""Bounded production MFFWs, controlled fanout variants and repaired full refresh.

The monotonic q cap generates exactly the eligible production-window subset.
No exact labels or historical witness names participate in ordering.
"""
from collections import defaultdict, deque
from . import lut_mffw as lm
from .mffw_runtime import WindowIndex, Reachability

def adjacency(net):
 nodes={g.name:g for g in net.gates};fans=defaultdict(set)
 for g in net.gates:
  for f in g.fanins:fans[f].add(g.name)
 return nodes,fans

def variant(net,w,root,nodes,fans):
 if root in net.outputs or not fans[root]:return None
 members=set(w.members)|fans[root]
 roots=tuple(sorted(n for n in members if n in net.outputs or fans[n]-members))
 leaves=tuple(sorted({f for n in members for f in nodes[n].fanins if f not in members}))
 return lm.Window(w.pivot,frozenset(members),roots,leaves,sum(lm.charged(nodes[n]) for n in members))

def eligible(w, config):return 2<=w.old_luts<=config.max_q and 0<len(w.leaves)<=config.max_leaves and 0<len(w.roots)<=config.max_roots

def bounded_windows(net,config,pivots=None):
 # Membership grows monotonically. Once charged members exceed max_q,
 # this pivot cannot produce an eligible final production window.
 nodes,fans=adjacency(net);po=set(net.outputs)
 for pivot in net.gates:
  if pivots is not None and pivot.name not in pivots:continue
  if not lm.charged(pivot):continue
  roots=set(fans[pivot.name])
  if not roots:continue
  if pivot.name in po:roots.add(pivot.name)
  if len(roots)>config.max_roots:continue
  members=set(roots);q=sum(lm.charged(nodes[n]) for n in members)
  if q>config.max_q:continue
  queue=deque(sorted(roots));covered=defaultdict(set)
  while queue and q<=config.max_q:
   n=queue.popleft()
   for f in set(nodes[n].fanins):
    if f not in nodes or f in members or f in po:continue
    covered[f].add(n)
    if covered[f]==fans[f]:members.add(f);q+=int(lm.charged(nodes[f]));queue.append(f)
  if q>config.max_q:continue
  leaves={f for n in members for f in nodes[n].fanins if f not in members}
  w=lm.Window(pivot.name,frozenset(members),tuple(sorted(roots)),tuple(sorted(leaves)),q)
  if eligible(w, config):yield w

class BoundedWindowIndex(WindowIndex):
 def __init__(self,net,config):
  self.config=config
  self.net=net;self.entries={w.pivot:w for w in bounded_windows(net,config)};self.dependents=defaultdict(set)
  for w in self.entries.values():
   for n in w.members|set(w.leaves):self.dependents[n].add(w.pivot)
  self.stats=dict(full_builds=1,incremental_updates=0,pivots_rebuilt=len(net.gates),eligible_only=True)
 def update(self,net):
  # An ineligible sibling pivot can become eligible after a shared cone shrinks.
  # An eligible-only dependency map cannot track that transition. Rebuild the
  # bounded inventory after each accepted gain; all work remains budgeted.
  previous=dict(self.stats)
  self.__init__(net,self.config)
  self.stats['full_builds']=previous['full_builds']+1
  self.stats['pivots_rebuilt']+=previous['pivots_rebuilt']
  self.stats['accepted_refreshes']=previous.get('accepted_refreshes',0)+1
  self.stats['refresh_policy']='bounded full rebuild after accepted gain'


def cyclic_fast(nodes,positions,w):
 # Exact same reachability question as production; share the immutable graph.
 roots=set(w.roots);floor=min(positions[r] for r in roots)
 todo=[n for n in w.leaves if positions.get(n,-1)>=floor];seen=set()
 while todo:
  n=todo.pop()
  if n in roots:return True
  if n in seen:continue
  seen.add(n)
  if n in nodes:todo.extend(f for f in nodes[n].fanins if positions.get(f,-1)>=floor)
 return False

def inventory(net,index):
 config=index.config
 nodes,fans=adjacency(net);positions={g.name:i for i,g in enumerate(net.gates)};items=[];seen=set();buckets=defaultdict(deque)
 for w in index.inventory():
  if not eligible(w,config):continue
  options=[(w,'native')]
  for root in sorted(w.roots)[:config.max_variants]:
   v=variant(net,w,root,nodes,fans)
   if v is not None:options.append((v,'fanout1'))
  for v,kind in options:
   sig=(v.members,v.roots)
   if sig in seen or not eligible(v,config) or cyclic_fast(nodes,positions,v):continue
   seen.add(sig);buckets[(min(len(v.roots),3),v.old_luts>4,kind)].append((v,kind))
 keys=sorted(buckets)
 while keys:
  active=[]
  for k in keys:
   if buckets[k]:items.append(buckets[k].popleft())
   if buckets[k]:active.append(k)
  keys=active
 return items


SIZE_NAMES=('small','medium','large')

def size_tier(q,config):
 return 'small' if q<=config.window_small_max else 'medium' if q<=config.window_medium_max else 'large'

class SizeWindowQueue:
 """Draw a size, then consume a structural candidate in that tier.

 Missing positive-weight tiers are excluded and remaining weights renormalize.
 A fixed tier never falls back. This RNG is separate from the solver stream.
 """
 def __init__(self,items,config,rng,stats):
  self.config,self.rng,self.stats=config,rng,stats
  self.weights=dict(zip(SIZE_NAMES,config.size_probabilities()))
  self.buckets={n:deque() for n in SIZE_NAMES}
  for item in items:self.buckets[size_tier(item[0].old_luts,config)].append(item)
  counts={n:len(self.buckets[n]) for n in SIZE_NAMES}
  stats.setdefault('inventories',[]).append(counts)
  stats.setdefault('selected',{n:0 for n in SIZE_NAMES})
  stats.setdefault('availability_patterns',{})
  self.last_selection=None
 def __len__(self):return sum(len(q) for n,q in self.buckets.items() if self.weights[n]>0)
 def __bool__(self):return any(self.buckets[n] and self.weights[n]>0 for n in SIZE_NAMES)
 def popleft(self):
  active=[n for n in SIZE_NAMES if self.buckets[n] and self.weights[n]>0]
  if not active:raise IndexError('no positive-weight window tier available')
  total=sum(self.weights[n] for n in active);draw=self.rng.random()*total;chosen=active[-1]
  for n in active:
   draw-=self.weights[n]
   if draw<0:chosen=n;break
  pattern=','.join(active)
  self.stats['availability_patterns'][pattern]=self.stats['availability_patterns'].get(pattern,0)+1
  self.stats['selected'][chosen]+=1
  self.last_selection=dict(tier=chosen,available=active,probabilities={n:self.weights[n]/total for n in active})
  return self.buckets[chosen].popleft()

def window_queue(items,config,rng,stats):
 return deque(items) if config.window_size_policy=='legacy' else SizeWindowQueue(items,config,rng,stats)

class RefiningReachability(Reachability):
 def __init__(self,net):self.allowances={};super().__init__(net,'auto')
 def mask(self,w,seconds):
  key=(self.mode,tuple(self.hashes[n] for n in w.leaves))
  if key in self.cache and not self.cache[key][1] and seconds>self.allowances.get(key,0)*1.5:self.cache.pop(key)
  result=super().mask(w,seconds);self.allowances[key]=max(seconds,self.allowances.get(key,0));return result


