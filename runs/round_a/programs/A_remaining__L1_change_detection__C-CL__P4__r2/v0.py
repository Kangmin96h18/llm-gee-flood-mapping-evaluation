import json, math
import numpy as np

def out(o):
    with open("result.json","w",encoding="utf-8") as f:
        json.dump(o,f,allow_nan=False)

def invalid():
    out({"status":"INVALID_INPUT","n":None,"mean":None,"std":None,"threshold":None,"flood":None})

def main():
    try:
        with open("input.json",encoding="utf-8") as f:
            d=json.load(f)
        pre=d["pre_db"]; post=d["post_db"]; kn=d["jrc_known"]; pe=d["permanent"]; k=d["k"]
    except Exception:
        return invalid()
    N=len(pre)
    if not (len(post)==N and len(kn)==N and len(pe)==N):
        return invalid()
    if isinstance(k,bool) or not isinstance(k,(int,float)) or not math.isfinite(k) or k<0:
        return invalid()
    for v in kn+pe:
        if not isinstance(v,bool):
            return invalid()
    for v in pre+post:
        if v is not None and (isinstance(v,bool) or not isinstance(v,(int,float))):
            return invalid()
    valid=[pre[i] is not None and post[i] is not None for i in range(N)]
    n=sum(valid)
    if n==0:
        return out({"status":"NO_VALID_PIXELS","n":0,"mean":None,"std":None,"threshold":None,"flood":[None]*N})
    D=np.array([post[i]-pre[i] if valid[i] else 0.0 for i in range(N)],dtype=float)
    Dv=D[np.array(valid)]
    mu=float(Dv.mean()); sd=float(Dv.std())
    T=mu-k*sd
    fl=[]
    for i in range(N):
        if not valid[i] or not kn[i]: fl.append(None)
        elif pe[i]: fl.append(0)
        elif D[i]<T: fl.append(1)
        else: fl.append(0)
    out({"status":"OK","n":int(n),"mean":mu,"std":sd,"threshold":float(T),"flood":fl})

main()