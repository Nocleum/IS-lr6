from __future__ import annotations
import math
from collections import defaultdict
from math import comb

def pass_curves(outcomes):
    """outcomes: mapping task_id -> sequence of booleans; omit incomplete tasks."""
    result=[]
    for k in range(1, min((len(v) for v in outcomes.values()), default=0)+1):
        vals=[]
        for runs in outcomes.values():
            if len(runs) < k: continue
            n,c=len(runs),sum(bool(x) for x in runs)
            vals.append((comb(c,k)/comb(n,k) if c>=k else 0.0,
                         1-comb(n-c,k)/comb(n,k) if n-c>=k else 1.0))
        if vals: result.append({"k":k,"pass^k":sum(x[0] for x in vals)/len(vals),"pass@k":sum(x[1] for x in vals)/len(vals),"tasks":len(vals)})
    return result

def wilson(successes, n, z=1.96):
    if n<=0: return [None,None]
    p=successes/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,center-half),min(1,center+half)]
