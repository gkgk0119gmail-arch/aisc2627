"""Book-level single-server simulation of admission policies on the soak's arrivals.
service = est(n) * PF + D ; first-token of the book's summary = start + est(n) * PF"""
import json, os, sys, math
def est(n):
    k=n/1000.0; return 0.283*k+0.00334*k*k
rq=[json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "c7_all86_k3", "requests.jsonl"))]
n=len(rq); dt=14382.3/(n-1)
books=[]; seen={}
for r in rq:
    b=int(r["id"].split("/")[1])
    if b not in seen:
        seen[b]=len(books); books.append(dict(b=b,a=r["seq"]*dt,n=r["input_tokens"],obs=r["ttft_s"]))
def run(policy, PF, D, gate=3, S=10.0):
    t=0.0; pending=[]; i=0; out={}
    order=sorted(books,key=lambda x:x["a"])
    while i<len(order) or pending:
        if not pending and order[i]["a"]>t: t=order[i]["a"]
        while i<len(order) and order[i]["a"]<=t: pending.append(order[i]); i+=1
        if policy=="fifo" or (policy=="cur" and len(pending)<gate): j=min(pending,key=lambda x:x["a"])
        elif policy=="cur": j=max(pending,key=lambda x:(t-x["a"])/x["n"])
        elif policy=="ratio": j=max(pending,key=lambda x:(t-x["a"])/est(x["n"]))
        elif policy=="edf": j=min(pending,key=lambda x:x["a"]+S*est(x["n"])*PF)
        elif policy=="sjf": j=min(pending,key=lambda x:x["n"])
        elif policy=="proj":  # serve the one whose projected stretch if delayed by the best alternative would be worst
            def cost(x):
                # max projected ratio over the others if x is served now
                m=(t-x["a"]+est(x["n"])*PF)/est(x["n"])
                for y in pending:
                    if y is x: continue
                    m=max(m,(t-y["a"]+est(x["n"])*PF+D+est(y["n"])*PF)/est(y["n"]))
                return m
            j=min(pending,key=cost)
        pending.remove(j)
        ft=t+est(j["n"])*PF
        out[j["b"]]=(ft-j["a"])/est(j["n"])
        t=ft+D
    return out
if __name__=="__main__":
    obs={x["b"]:x["obs"]/est(x["n"]) for x in books}
    for PF,D in ((1.0,40),(1.1,40),(1.0,60),(1.15,50),(1.2,60)):
        o=run("cur",PF,D)
        err=math.sqrt(sum((o[b]-obs[b])**2 for b in obs)/len(obs))
        print("calib PF=%.2f D=%d: rmse %.2f sim max %.1f (obs max %.1f) sim>10: %d obs>10: %d"%(PF,D,err,max(o.values()),max(obs.values()),sum(v>10 for v in o.values()),sum(v>10 for v in obs.values())))
    print()
    for PF,D in ((1.1,40),(1.05,50),(1.12,42),(1.14,40)):
        print("PF=%.2f D=%d"%(PF,D))
        for pol,kw in (("fifo",{}),("cur",{}),("cur",{"gate":2}),("ratio",{}),("edf",{"S":10}),("edf",{"S":6}),("edf",{"S":20}),("sjf",{}),("proj",{})):
            o=run(pol,PF,D,**kw); v=sorted(o.values())
            long=[o[x["b"]] for x in books if x["n"]>180000]; short=[o[x["b"]] for x in books if x["n"]<100000]
            print("  %-5s %-12s max %5.1f  p95 %5.1f  mean %4.1f  >10x %2d  >8x %2d | long(>180k) max %4.1f  short(<100k) max %4.1f"%(pol,str(kw),v[-1],v[int(len(v)*.95)],sum(v)/len(v),sum(x>10 for x in v),sum(x>8 for x in v),max(long),max(short)))
