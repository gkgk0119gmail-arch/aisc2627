"""Unit checks for the host-warm class of edf.py. usage: test_warm.py [path to edf.py] (default: the one in this tree)"""
import sys, types, time, itertools, os, importlib.util
from collections import deque
class RequestStatus: WAITING=1; BLOCKED=2
class Q(deque):
    def prepend_request(self,r): self.appendleft(r)
    def remove_requests(self,rs):
        s=set(id(x) for x in rs); keep=[x for x in self if id(x) not in s]; self.clear(); self.extend(keep)
class Pool:
    free=267
    def get_num_free_blocks(self): return self.free
class KV:
    usage=0.5
    def __init__(self): self.c={}; self.block_pool=Pool()
    def get_num_cached_tokens(self,r): return self.c.get(r.book,0)
class CC: block_size=1088
class Scheduler:
    cache_aware_window=16; cache_aware_threshold=0.0; _spec_decode_step_blocks=7; cache_config=CC()
    def __init__(self): self.waiting=Q(); self.running=[]; self.kv_cache_manager=KV(); self.res=0
    def _inflight_prefill_reserved_blocks(self): return self.res
    def _reorder_waiting_by_cached_prefix(self): self.upstream=getattr(self,"upstream",0)+1
m1=types.ModuleType("vllm.v1.core.sched.scheduler"); m2=types.ModuleType("vllm.v1.request"); m2.RequestStatus=RequestStatus
for n in ("vllm","vllm.v1","vllm.v1.core","vllm.v1.core.sched"): sys.modules[n]=types.ModuleType(n)
sys.modules["vllm.v1.core.sched.scheduler"]=m1; sys.modules["vllm.v1.request"]=m2
EDF=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","aisc_patches","aisc_patches","edf.py")
spec=importlib.util.spec_from_file_location("edf",EDF); edf=importlib.util.module_from_spec(spec); spec.loader.exec_module(edf)
class R:
    def __init__(s,book,n,arr,status=RequestStatus.WAITING,comp=0,mt=128):
        s.book=book; s.num_prompt_tokens=n; s.arrival_time=arr; s.status=status; s.num_computed_tokens=comp; s.max_tokens=mt
        s.prompt_token_ids=[sum(map(ord,book))*7919%100000]*2200
    def __repr__(s): return "%s:%dk"%(s.book,s.num_prompt_tokens//1000)
now=time.time()
def mk(book,n,age,k=6,mt=128): return [R(book,n,now-age+5*i,mt=mt) for i in range(k)]
def fresh(env):
    for k in ("AISC_HOST_WARM","AISC_HOST_WARM_TOKENS","KV_OFFLOAD_GIB","AISC_EDF_CAP","AISC_EDF_PRIOR"): os.environ.pop(k,None)
    os.environ.update(env)
    class Sch(Scheduler): pass
    Sch._reorder_waiting_by_cached_prefix=lambda self: setattr(self,"upstream",getattr(self,"upstream",0)+1)
    m1.Scheduler=Sch; logs=[]; edf.enable(lambda f,*a: logs.append(f%a)); return Sch, logs
def books(s): return [k for k,_ in itertools.groupby(r.book for r in s.waiting)]
def complete(s, book, n):  # a request of this book finishes its prefill while running
    r=R(book,n,now-500,comp=n); s.running=[r]; s._reorder_waiting_by_cached_prefix(); s.running=[]
def go(s, free=267, res=0):
    s.kv_cache_manager.block_pool.free=free; s.res=res; s._reorder_waiting_by_cached_prefix(); return books(s)
# block needs (+9): 30k -> 37, 90k -> 92, 120k -> 120, 150k -> 147, 200k -> 193; the fake pool reports free - res - 7

# A. switch off: a previously completed book changes nothing (below the gate -> upstream; above -> deadline order)
Sch,_=fresh({"AISC_EDF_PRIOR":"0.33","AISC_EDF_CAP":"2700"})
s=Sch(); complete(s,"W",120000); s.waiting.extend(mk("A",150000,100)+mk("W",120000,50,2)); u=getattr(s,"upstream",0)
assert go(s,res=100)==["A","W"] and s.upstream==u+1, (books(s), s.upstream); print("A off: unchanged, upstream order used")
Sch,logs=fresh({"AISC_HOST_WARM":"1","AISC_EDF_PRIOR":"0.33","AISC_EDF_CAP":"2700","KV_OFFLOAD_GIB":"192"})
def q(*parts):
    s=Sch()
    for b,n in (("W",120000),("W2",200000),("V",30000)): complete(s,b,n)
    for p_ in parts: s.waiting.extend(p_)
    return s
# B. a cold prefill is in flight (100 blocks still reserved): the host-warm request rides along, cold order unchanged
s=q(mk("A",150000,100),mk("B",90000,80,2),mk("W",120000,50,1))
assert go(s,res=100)==["W","A","B"], books(s); print("B in flight:", books(s), "|", logs[-1])
before=list(s.waiting); s._reorder_waiting_by_cached_prefix(); assert before==list(s.waiting); print("B stable on second call")
# C. nothing in flight and the cold book fits now but not beside it: the cold book starts, it does not go ahead
s=q(mk("A",150000,100),mk("W",120000,50,1)); u=getattr(s,"upstream",0)
assert go(s,res=0)==["A","W"] and s.upstream==u+1, books(s); print("C idle, would take the cold book's room:", books(s))
# D. nothing in flight but both fit (a 30k book beside the 150k cold book): goes ahead
s=q(mk("A",150000,100),mk("V",30000,50,2))
assert go(s,res=0)==["V","A"], books(s); print("D idle, both fit:", books(s))
# E. a cold prefill is in flight (the cold book could not start now anyway): goes ahead, whatever the answer length
s=q(mk("A",150000,100),mk("W",120000,50,1,mt=1200))
assert go(s,free=220,res=30)==["W","A"], books(s); print("E prefill in flight, takes the room for now:", books(s))
# K. the cold book does not fit and nothing is being prefilled: host copies go ahead until the cold book has been
#    held for its allowance (0.25 x solo; 150k tokens at 0.33 s/unit: 34 s), then they stay behind it
class Clock:
    t=now
    def time(self): return self.t
ck=Clock(); edf.time=ck
s=q(mk("A",150000,100,1)); n=0
while n<60:
    s.waiting.append(R("W",120000,ck.t-1,mt=128)); n+=1
    if go(s,free=140,res=0)[0]!="W": break
    s.waiting.remove(s.waiting[0]); ck.t+=1.0   # the host-warm request is admitted, a second later the next arrives
assert 33<=n<=37, n; print("K held allowance: %d one-second steps went ahead, then"%(n-1), books(s))
ck.t+=1.0; assert go(s,free=140,res=0)[0]=="A", books(s)
# ... and a fresh cold book gets a fresh allowance
s2=q(mk("B",150000,100,1),mk("W",120000,50,1)); assert go(s2,free=140,res=0)==["W","B"], books(s2); print("K per cold request: ok")
# L. once a request that stays in the cold order is past its deadline, nothing goes ahead any more
#    (150k tokens at 0.33 s/unit: deadline 12 x 137 s = 1645 s after arrival; 30k: 161 s)
s=q([R("A",150000,ck.t-1700)],[R("W",120000,ck.t-50)])
assert go(s,free=140,res=0)==["A","W"], books(s)
# (W stays a cold book, so three cold books wait, the gate is on and the order is by deadline: B is late, then W, A)
s=q([R("A",150000,ck.t-100)],[R("B",30000,ck.t-500)],[R("W",120000,ck.t-50)])
assert go(s,free=140,res=0)==["B","W","A"], books(s)
s=q([R("A",150000,ck.t-100)],[R("B",30000,ck.t-100)],[R("W",120000,ck.t-50)])
assert go(s,free=140,res=0)==["W","A","B"], books(s); print("L somebody late: no host copy goes ahead")
# a late host-warm request that fits still goes itself
s=q([R("A",150000,ck.t-100)],[R("W",120000,ck.t-2000)])
assert go(s,free=140,res=0)==["W","A"], books(s); print("L late host copy that fits: goes")
edf.time=time
# F. no room beside the reservation: stays in the cold order; several candidates share the room in arrival order
s=q(mk("A",150000,100,2),mk("W2",200000,60,2),mk("W",120000,50,2))
assert go(s,res=120)==["W","A","W2"], books(s)
s=q(mk("A",150000,100,2),mk("W",120000,60,1),mk("V",30000,50,1),mk("W",120000,40,1))
assert go(s,free=267,res=100)==["W","V","A","W"], books(s); print("F room is shared in arrival order:", books(s))
# G. GPU-cached still first; above the gate cold books keep deadline order; a moved book does not count for the gate
s=q(mk("L1",234000,1100,2),mk("L2",204000,800,2),mk("S1",69000,60,2),mk("W",120000,50,2),mk("C",150000,30,2)); s.kv_cache_manager.c["C"]=148000
assert go(s,res=100)[:2]==["C","W"], books(s); print("G gate on:", books(s))
s=q(mk("L1",234000,1100,2),mk("S1",69000,60,2),mk("W",120000,50,1))
assert go(s,res=100)==["W","L1","S1"], books(s); print("G gate count:", books(s))
# H. no cold request waiting: every host-warm request that fits goes (order is arrival anyway)
s=q(mk("W",120000,50,2),mk("V",30000,40,2)); assert go(s,res=0)==["W","V"]; print("H no cold book waiting: ok")
# I. tracked books are bounded by the store size (3 GiB -> 157k tokens: the older 150k book is forgotten)
Sch,_=fresh({"AISC_HOST_WARM":"1","KV_OFFLOAD_GIB":"3"})
s=Sch(); complete(s,"W1",150000); complete(s,"W2",150000); s.waiting.extend(mk("A",150000,100,2)+mk("W1",150000,60,1)+mk("W2",150000,50,1))
assert go(s,res=100)==["W2","A","W1"], books(s); print("I store bound:", books(s))
# J. short prompts are never host-warm
Sch,_=fresh({"AISC_HOST_WARM":"1"})
s=Sch(); complete(s,"T",5000); s.waiting.extend(mk("A",150000,100,2)+mk("T",5000,50,2)); u=getattr(s,"upstream",0)
assert go(s,res=100)==["A","T"] and s.upstream==u+1; print("J short prompts untouched")
print("all host-warm checks passed")
