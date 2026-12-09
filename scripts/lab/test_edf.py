import sys, types, time, itertools, os
from collections import deque
# fake vllm modules
class RequestStatus: WAITING=1; BLOCKED=2
class Q(deque):
    def prepend_request(self,r): self.appendleft(r)
    def remove_requests(self,rs):
        s=set(id(x) for x in rs); keep=[x for x in self if id(x) not in s]; self.clear(); self.extend(keep)
class KV:
    usage=0.5
    def __init__(self): self.c={}
    def get_num_cached_tokens(self,r): return self.c.get(r.book,0)
class Scheduler:
    cache_aware_window=16; cache_aware_threshold=0.0
    def __init__(self): self.waiting=Q(); self.running=[]; self.kv_cache_manager=KV()
    def _reorder_waiting_by_cached_prefix(self): self.upstream=getattr(self,"upstream",0)+1
m1=types.ModuleType("vllm.v1.core.sched.scheduler"); m1.Scheduler=Scheduler
m2=types.ModuleType("vllm.v1.request"); m2.RequestStatus=RequestStatus
for n in ("vllm","vllm.v1","vllm.v1.core","vllm.v1.core.sched"): sys.modules[n]=types.ModuleType(n)
sys.modules["vllm.v1.core.sched.scheduler"]=m1; sys.modules["vllm.v1.request"]=m2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aisc_patches", "aisc_patches"))
os.environ["AISC_EDF_DEBUG"]="1"
import importlib.util
spec=importlib.util.spec_from_file_location("edf",os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aisc_patches", "aisc_patches", "edf.py")); edf=importlib.util.module_from_spec(spec); spec.loader.exec_module(edf)
logs=[]
edf.enable(lambda f,*a: print("LOG", f%a))
class R:
    def __init__(s,book,n,arr,status=RequestStatus.WAITING,comp=0):
        s.book=book; s.num_prompt_tokens=n; s.arrival_time=arr; s.status=status; s.num_computed_tokens=comp
        s.prompt_token_ids=[sum(map(ord,book))*7919%100000]*2200
    def __repr__(s): return "%s:%dk"%(s.book,s.num_prompt_tokens//1000)
now=time.time()
def mk(book,n,age,k=6): return [R(book,n,now-age+5*i) for i in range(k)]
# 1. below gate: 2 cold books -> upstream
s=Scheduler(); s.waiting.extend(mk("A",234000,600)+mk("B",70000,100)); s._reorder_waiting_by_cached_prefix()
print("below gate -> upstream called:", getattr(s,"upstream",0), [str(r) for r in list(s.waiting)[:3]])
# 2. deep backlog: 4 long books waiting long, short book arrives at position 24+
s=Scheduler(); s.waiting.extend(mk("L1",234000,1100)+mk("L2",204000,800)+mk("L3",200000,600)+mk("L4",192000,500)+mk("S1",69000,60)+mk("M1",101000,200))
s._reorder_waiting_by_cached_prefix()
print("deep backlog order:", [k for k,_ in itertools.groupby(r.book for r in s.waiting)], "n", len(s.waiting))
# inside-book arrival order preserved?
for b in ("L1","S1","M1"):
    a=[r.arrival_time for r in s.waiting if r.book==b]; assert a==sorted(a), b
# 3. cached siblings in window go first, blocked request keeps its position
s=Scheduler(); w=mk("L1",234000,1100)+mk("L2",204000,800)+mk("C",150000,30,3)+mk("S1",69000,60)
w[2].status=RequestStatus.BLOCKED; s.kv_cache_manager.c["C"]=148000; s.waiting.extend(w); s._reorder_waiting_by_cached_prefix()
print("cached first:", [str(r) for r in list(s.waiting)[:6]], "| blocked still at 2:", s.waiting[2] is w[2])
# 4. idempotent: second call moves nothing
before=list(s.waiting); s._reorder_waiting_by_cached_prefix(); print("stable:", before==list(s.waiting))
# 5. scale measurement
s=Scheduler(); r=R("X",100000,now-50,comp=2176); s.running=[r]; s._reorder_waiting_by_cached_prefix()
r._aisc_pf[0]-=30.0; r.num_computed_tokens=100000; s._reorder_waiting_by_cached_prefix()

# 6. deadline cap (AISC_EDF_CAP): a 248k book that has waited 2300 s goes before later short books
def fresh(env):
    os.environ.update(env)
    class Sch(Scheduler): pass
    Sch._reorder_waiting_by_cached_prefix=lambda self: setattr(self,"upstream",getattr(self,"upstream",0)+1)
    m1.Scheduler=Sch; edf.enable(lambda f,*a: None); return Sch
for capv,want in (("0",["S1","M1","M2","L"]),("2700",["L","S1","M1","M2"])):
    Sch=fresh({"AISC_EDF_PRIOR":"0.33","AISC_EDF_CAP":capv})
    s=Sch(); s.waiting.extend(mk("L",248000,2300)+mk("M2",150000,150)+mk("S1",69000,60)+mk("M1",101000,200)); s._reorder_waiting_by_cached_prefix()
    got=[k for k,_ in itertools.groupby(r.book for r in s.waiting)]
    print("cap %s order:"%capv, got); assert got==want, (got,want)
print("all cap checks passed")
