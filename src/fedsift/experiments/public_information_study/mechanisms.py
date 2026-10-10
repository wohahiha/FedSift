from __future__ import annotations
import math,time
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from fedsift.experiments.mechanism_study.kernel import features_with_bias

def public_fit(data, strength):
    role=data['public_pool'];x=features_with_bias(role);y=np.asarray(role['labels'])
    start=time.perf_counter()
    def objective(w):
        z=x@w;r=w.copy();r[-1]=0
        return float(np.mean(np.logaddexp(0,z)-y*z)+strength*np.dot(r,r)/2),x.T@(expit(z)-y)/len(y)+strength*r
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=1000,gtol=1e-8,ftol=1e-12,maxls=40))
    ok=bool(fit.success and np.isfinite(fit.x).all())
    return (fit.x if ok else np.asarray(data['initial_parameters'])),dict(status='complete' if ok else 'fallback',
        message=str(fit.message),iterations=int(fit.nit),objective=float(fit.fun),strength=strength,
        elapsed_seconds=time.perf_counter()-start,label_count=len(y),row_ids=role['row_ids'])

def line_search(w,proposal,x,y,cfg):
    spec=cfg['psg']['line'];d=proposal-w;z=x@w;q=x@d;n=len(y)
    upper=float(spec.get('upper',1));budget=int(spec.get('budget',5));stable=spec.get('loss','stable')=='stable'
    values={};started=time.perf_counter()
    def evaluate(a):
        a=float(a)
        if a in values:return values[a]
        zz=z+a*q
        if stable:loss=np.logaddexp(0,zz)-y*zz
        else:
            pp=np.clip(expit(x@(w+a*d)),1e-7,1-1e-7)
            loss=np.asarray([-math.log(p) if yi else -math.log1p(-p) for p,yi in zip(pp,y)])
        out=dict(alpha=a,mean=float(math.fsum(loss)/n),derivative=float(np.mean(q*(expit(zz)-y))),losses=loss)
        values[a]=out;return out
    if spec.get('search','grid')=='grid':
        for a in np.linspace(0,upper,budget):evaluate(a)
    else:
        for a in sorted({0.,1.,upper}):evaluate(a)
        lo,hi=0.,upper
        if values[lo]['derivative']<0 and values[hi]['derivative']>0:
            while len(values)<budget and hi-lo>1e-4:
                mid=(lo+hi)/2;v=evaluate(mid)
                if v['derivative']<0:lo=mid
                else:hi=mid
    selector=spec.get('selector','sift');ref=float(spec.get('reference',1));fallback=float(spec.get('fallback',ref))
    if selector=='argmin':eligible=list(values)
    else:
        if ref not in values or fallback not in values:raise ValueError('Reference and fallback require evaluated points')
        eligible=[]
        for a,v in values.items():
            diff=values[ref]['losses']-v['losses'];gain=math.fsum(diff)/n
            se=math.sqrt(math.fsum((float(t)-gain)**2 for t in diff)/(n-1)/n)
            v.update(gain=gain,se=se,supported=bool(gain>cfg['sift']['minimum_control_improvement'] and gain-cfg['sift']['safety_margin_z']*se>0))
            if v['supported']:eligible.append(a)
    if eligible:
        best=min(values[a]['mean'] for a in eligible)
        alpha=max(a for a in eligible if values[a]['mean']<=best+1e-12)
    else:alpha=fallback
    output=[dict(v,losses=v['losses'].tolist()) for a,v in sorted(values.items())]
    return float(alpha),dict(points=output,evaluations=len(values),elapsed_seconds=time.perf_counter()-started,
        selected=alpha,upper=upper,reference=ref,fallback=fallback)

def curvature(x,w,spec):
    p=expit(x@w);h=x.T@((p*(1-p))[:,None]*x)/len(x);dim=len(w)
    kind=spec.get('kind','identity')
    if kind=='identity' or np.trace(h)<=0:return np.eye(dim),dict(spectrum=[1.]*dim,condition=1.,adjusted=0.,zero_curvature=bool(np.trace(h)<=0))
    if kind=='diagonal':eigen=np.maximum(np.diag(h),0);vectors=np.eye(dim)
    else:eigen,vectors=np.linalg.eigh(h);eigen=np.maximum(eigen,0)
    a=1/(eigen/max(float(np.trace(h)/dim),1e-12)+spec.get('zeta',1.))
    cutoff=a.max()/spec.get('condition_bound',10.);adjusted=float(np.mean(a<cutoff));a=np.maximum(a,cutoff);a/=a.mean()
    m=(vectors*a)@vectors.T
    return m,dict(spectrum=eigen.tolist(),transform_spectrum=a.tolist(),condition=float(a.max()/a.min()),adjusted=adjusted,zero_curvature=False)

def transform(d,m,mode='preserve'):
    md=m@d;dn=float(np.linalg.norm(d));mn=float(np.linalg.norm(md))
    if dn==0:return d.copy(),dict(parent_norm=0.,raw_norm=0.,cosine=None,fallback=False)
    if mn<=np.finfo(float).tiny or not np.isfinite(md).all():return d.copy(),dict(parent_norm=dn,raw_norm=mn,cosine=None,fallback=True)
    out=md if mode=='raw' else (d*mn/dn if mode=='scalar' else md*dn/mn)
    return out,dict(parent_norm=dn,raw_norm=mn,cosine=float(np.dot(d,out)/(dn*np.linalg.norm(out))),fallback=False)
