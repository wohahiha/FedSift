from __future__ import annotations
import itertools
from .common import *
from fedsift.experiments.mechanism_study.space import local_grid,extend_boundary

def mechanisms(direction,parents_map=None):
    pp=parents_map or read(OUT/'parents.json');pools={}
    for scope in scopes():
        parent=pp[scope+'/sift']
        for rule in RULES:
            base=project(parent,rule);pools[f'{scope}/{direction}_parent_{rule}']=[base]
            if direction=='P':
                for prep,ctrl in itertools.product(('P','A','B'),repeat=2):
                    if prep==ctrl=='P':continue
                    pools[f'{scope}/P_{prep}{ctrl}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl=ctrl))]
            elif direction=='L' and rule!='full':
                for search,upper,budget in itertools.product(('grid','bisection'),(1,2),(5,9,17)):
                    for selector,ref in ([('argmin',1)] if rule=='simple' else [('sift',0),('sift',1)]):
                        name=f'L_{search}_u{upper}_n{budget}_r{ref}_{rule}'
                        pools[f'{scope}/{name}']=[recipe(base,line=dict(search=search,upper=upper,budget=budget,selector=selector,reference=ref,fallback=ref,loss='stable'))]
                if rule=='sift':
                    for loss in ('clipped','stable'):
                        pools[f'{scope}/L_bridge_{loss}_{rule}']=[recipe(base,line=dict(search='grid',upper=1,budget=5,selector='sift',reference=1,fallback=1,loss=loss))]
            elif direction=='G':
                for kind,zeta in itertools.product(('diagonal','full'),(.1,1.,10.)):
                    pools[f'{scope}/G_{kind}_z{zeta}_{rule}']=[recipe(base,geometry=dict(kind=kind,zeta=zeta,condition_bound=10,refresh=5,length='preserve'))]
    return pools

def own_parents(pools,direction):
    pp=read(OUT/'parents.json');out={}
    for scope,configs in pools.items():
        root,label=scope.rsplit('/',1);rule=next(r for r in sorted(ALL_RULES,key=len,reverse=True) if label.endswith('_'+r))
        out[scope]=[recipe(pp[root+'/'+rule],**cfg.get('psg',{})) for cfg in configs]
    for root in scopes():
        for rule in ALL_RULES:out[f'{root}/{direction}_parent_{rule}']=[pp[root+'/'+rule]]
    return out

def best(ranks,count=1):
    out={}
    for scope,rows in ranks.items():
        good=[r['config'] for r in rows if r['score'] is not None]
        if not good:raise ValueError('Candidate family requires valid DEV evidence: '+scope)
        out[scope]=good[:count]
    return out
def scale(pools):return {scope:distinct([n for c in configs for n in local_grid(c)]) for scope,configs in pools.items()}
def clip_l2(pools):
    out={}
    for scope,configs in pools.items():
        values=[]
        for cfg in configs:
            c0=cfg.get('research',{}).get('clip_norm',1.);l0=cfg.get('research',{}).get('l2',0.)
            for cc,ll in itertools.product((c0/2,c0,2*c0),(0,l0/3,l0,3*l0) if l0 else (0,.001,.01,.1)):
                values.append(changed(cfg,clip_norm=cc,l2=ll,gamma=0))
        out[scope]=distinct(values)
    return out
def boundary(ranks):
    out={}
    for scope,rows in ranks.items():
        good=[r for r in rows if r['score'] is not None];values=[]
        if good:values=extend_boundary(good[0]['config'],good)
        out[scope]=distinct([good[0]['config'],*values]) if good else []
    return out
