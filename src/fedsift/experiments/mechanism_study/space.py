from __future__ import annotations

import copy
import numpy as np
from scipy.stats import qmc
from .common import digest, seed_for
from fedsift import candidate_space as cs

def distinct(configs):
    result, seen = [], set()
    for cfg in configs:
        key = digest(cfg)
        if key not in seen:
            seen.add(key); result.append(cfg)
    return result

def rho_to_parameters(rho):
    candidates = [(abs(np.log(t/rho)), t, t/rho) for t in cs.FEDADAM_TAU.choices
                  if cs.LOCAL_LR.low <= t/rho <= cs.LOCAL_LR.high]
    if not candidates:
        raise ValueError(f'No legal representation for rho={rho}')
    _, tau, local = min(candidates)
    return float(local), float(tau)

def prior_quantiles():
    rng = np.random.default_rng(seed_for('prior-quantiles'))
    n = 2**18
    lr = np.exp(rng.uniform(np.log(cs.LOCAL_LR.low),np.log(cs.LOCAL_LR.high),n))
    tau = rng.choice(cs.FEDADAM_TAU.choices,n)
    ratio = rng.uniform(1.1,1.8,n)/rng.uniform(.65,.95,n)
    return np.sort(tau/lr), np.sort(ratio)

def roster(method, catalog, space, count=96, quantiles=None):
    design = cs.DEFAULT_DESIGN_SEED if catalog == 0 else digest(['loop-catalog',catalog])
    prefix = [r['parameters'] for r in cs._build_method_roster(method,24,design)['candidates']]
    prefix = distinct(prefix)
    if len(prefix) != 24:
        raise ValueError('Historical 24 prefix unexpectedly has duplicate configurations')
    if count <= 24:
        return prefix[:count]
    dims = list(cs.METHOD_DIMENSIONS[method])
    effective = space == 'effective' and any(d.path == ('backend','tau') for d in dims)
    time_schedule = any(d.path == ('privacy_schedule','saving_sigma_factor') for d in dims)
    removed = {('local_optimizer','learning_rate'), ('backend','tau')} if effective else set()
    if effective and time_schedule:
        removed |= {('privacy_schedule','saving_sigma_factor'),('privacy_schedule','spending_sigma_factor')}
    retained = [d for d in dims if d.path not in removed]
    dimension = len(retained) + int(effective) + int(effective and time_schedule)
    points = qmc.Sobol(dimension,scramble=True,seed=seed_for('sobol',catalog,space,method)).random_base2(10)
    qq = prior_quantiles() if effective and quantiles is None else quantiles
    candidates = list(prefix); seen = {digest(c) for c in candidates}
    for row in points:
        c = copy.deepcopy(cs._base_parameters(method))
        for d, coordinate in zip(retained,row):
            cs._set_path(c,d.path,d.map_coordinate(float(coordinate)))
        pos = len(retained)
        if effective:
            rho = float(np.quantile(qq[0],row[pos])); pos += 1
            local,tau = rho_to_parameters(rho)
            c['local_optimizer']['learning_rate'] = local; c['backend']['tau'] = tau
            if time_schedule:
                ratio = float(np.quantile(qq[1],row[pos]))
                low, high = max(.65,1.1/ratio), min(.95,1.8/ratio)
                spending = (low+high)/2
                c['privacy_schedule'].update(saving_sigma_factor=ratio*spending,spending_sigma_factor=spending)
        key = digest(c)
        if key not in seen:
            candidates.append(c); seen.add(key)
        if len(candidates) == count:
            return candidates
    raise ValueError('Unable to fill unique Sobol candidates')

def local_grid(cfg, multipliers=(.25,.5,1.,2.)):
    result = []
    if cfg['backend']['name'] == 'weighted_average':
        for scale in multipliers:
            c = copy.deepcopy(cfg); c['local_optimizer']['learning_rate'] *= scale; result.append(c)
    else:
        for server in multipliers:
            for damping in multipliers:
                c = copy.deepcopy(cfg)
                c['backend']['server_learning_rate'] *= server
                c['backend']['tau'] *= damping
                result.append(c)
    return distinct(result)

def extend_boundary(center, scored):
    """One extra factor-two row/column only after a monotonic edge improvement."""
    if center['backend']['name'] == 'weighted_average':
        axes = [('local_optimizer','learning_rate')]
    else:
        axes = [('backend','server_learning_rate'),('backend','tau')]
    extra = []
    best = min(scored, key=lambda x:(x['score'],digest(x['config'])))['config']
    for block,key in axes:
        others = [(b,k) for b,k in axes if (b,k)!=(block,key)]
        rows = [r for r in scored if all(r['config'][b][k] == best[b][k] for b,k in others)]
        rows.sort(key=lambda r:r['config'][block][key])
        if len(rows)<2:
            continue
        for edge,neighbor,factor in ((rows[0],rows[1],.5),(rows[-1],rows[-2],2.)):
            if digest(edge['config']) == digest(best) and edge['score'] < neighbor['score']-1e-12:
                c = copy.deepcopy(best); c[block][key] *= factor; extra.append(c)
    return distinct(extra)
