import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_policy as sp
est=sp.est; books=sp.books
def run(policy, PF, D, gate=3, S=10.0, W=None, scale=1.0):
    t=0.0; pending=[]; i=0; out={}
    order=sorted(books,key=lambda x:x["a"])
    while i<len(order) or pending:
        if not pending and order[i]["a"]>t: t=order[i]["a"]
        while i<len(order) and order[i]["a"]<=t: pending.append(order[i]); i+=1
        vis=sorted(pending,key=lambda x:x["a"])
        if W: vis=vis[:W]
        if len(vis)<gate: j=vis[0]
        elif policy=="cur": j=max(vis,key=lambda x:(t-x["a"])/x["n"])
        elif policy=="edf": j=min(vis,key=lambda x:x["a"]+S*est(x["n"])*scale)
        pending.remove(j)
        ft=t+est(j["n"])*PF
        out[j["b"]]=(ft-j["a"])/est(j["n"])
        t=ft+D
    return out
def show(tag,o):
    v=sorted(o.values()); print("  %-26s max %5.1f p95 %5.1f mean %4.1f >10x %2d >8x %2d"%(tag,v[-1],v[int(len(v)*.95)],sum(v)/len(v),sum(x>10 for x in v),sum(x>8 for x in v)))
obs={x["b"]:x["obs"]/est(x["n"]) for x in books}
for PF,D in ((1.1,40),(1.12,42),(1.05,50)):
    print("PF=%.2f D=%d"%(PF,D))
    for W in (None,3,4):
        o=run("cur",PF,D,W=W); err=math.sqrt(sum((o[b]-obs[b])**2 for b in obs)/len(obs)); show("cur W=%s rmse %.2f"%(W,err),o)
    for W in (None,3,4,6):
        show("edf S=10 W=%s"%W,run("edf",PF,D,W=W))
    for S in (5,7,8,10,12,14,17,20,30): show("edf S=%d"%S,run("edf",PF,D,S=S))
    for g in (2,3,4): show("edf S=12 gate=%d"%g,run("edf",PF,D,S=12,gate=g))
