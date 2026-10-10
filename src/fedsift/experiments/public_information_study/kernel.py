"""Public benchmark kernel with role, line-search and geometry experiments."""
from __future__ import annotations

import math
import time
from functools import lru_cache

from .common import digest
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from fedsift.benchmark_metrics import metrics, sensitivity_threshold, loss_values
from .mechanisms import public_fit, line_search, curvature, transform

def features_with_bias(role):
    matrix=np.asarray(role['features'],dtype=np.float64)
    return np.column_stack((matrix,np.ones(len(matrix))))

def server_update(parameters,delta,first_moment,second_moment,backend):
    if backend['name']=='weighted_average':
        return parameters+delta,first_moment,second_moment
    first=backend['beta1']*first_moment+(1-backend['beta1'])*delta
    if backend['name']=='fedyogi_paper_aligned':
        second=second_moment-(1-backend['beta2'])*delta**2*np.sign(second_moment-delta**2)
    elif backend['name']=='fedadam_paper_aligned':
        second=backend['beta2']*second_moment+(1-backend['beta2'])*delta**2
    else:
        raise ValueError('Unknown server backend')
    if np.any(second<0):raise ValueError('Negative second moment')
    return parameters+backend['server_learning_rate']*first/(np.sqrt(second)+backend['tau']),first,second

def validate_data(data):
    seen_rows, seen_groups = set(), set()
    for name, role in data['roles'].items():
        n = len(role['labels'])
        if any(len(role[k]) != n for k in ('features', 'row_ids', 'group_ids')):
            raise ValueError('Role length mismatch')
        if seen_rows.intersection(role['row_ids']) or seen_groups.intersection(role['group_ids']):
            raise ValueError('Record/group role leakage')
        seen_rows.update(role['row_ids']); seen_groups.update(role['group_ids'])
        if set(role['labels']) != {0, 1}:
            raise ValueError('Both classes required')
        if name.startswith('client_') and role['reference_count'] != n:
            raise ValueError('Public benchmark reference counts must equal materialized slots')

def arrays(data):
    return {k: (features_with_bias(v), np.asarray(v['labels'], dtype=np.int64))
            for k, v in data['roles'].items()}

@lru_cache(maxsize=1024)
def normals(dataset, repeat, fold, inner, seed, dimension, study, mode, rounds=50, clients=5):
    result = np.empty((rounds, clients, dimension))
    for t in range(1, rounds + 1):
        for k in range(clients):
            if mode == 'legacy_v1':
                key = [dataset, fold, inner, seed, k, t, 'gaussian_noise']
            elif mode == 'scoped_v1':
                key = [study, dataset, repeat, fold, inner, seed, k, t, 'gaussian_noise_v1']
            else:
                raise ValueError('Unknown noise mode')
            result[t-1, k] = np.random.default_rng(int(digest(key)[:16], 16)).normal(size=dimension)
    result.flags.writeable = False
    return result

def choose_alpha(w, proposal, x, y, cfg):
    rule = cfg['control_rule']
    alphas = np.asarray(rule['step_candidates'])
    # Use the same loss convention, scalar dot products and fsum means as the
    # reference rule; retain larger-alpha ties and the full-step fallback.
    losses = []
    for a in alphas:
        p = np.clip(expit(x @ (w + a*(proposal-w))), 1e-7, 1-1e-7)
        losses.append(np.asarray([-math.log(q) if label else -math.log1p(-q)
                                  for q, label in zip(p, y)]))
    means = [math.fsum(v)/len(v) for v in losses]
    if rule['name'] == 'public_argmin_mean_logloss':
        idx = min(range(len(alphas)), key=lambda i: (means[i], -alphas[i]))
        return float(alphas[idx])
    if rule['name'] != 'fedsift_supported_override':
        raise ValueError('Unknown rule')
    full = list(alphas).index(1.0)
    acceptable = []
    for i, a in enumerate(alphas):
        if a == 1:
            continue
        diff = losses[full] - losses[i]
        gain = math.fsum(diff)/len(diff)
        se = math.sqrt(math.fsum((float(v)-gain)**2 for v in diff)/(len(diff)-1)/len(diff))
        if gain > cfg['sift']['minimum_control_improvement'] and gain-cfg['sift']['safety_margin_z']*se > 0:
            acceptable.append(i)
    idx = min(acceptable, key=lambda i: (means[i], -alphas[i])) if acceptable else full
    return float(alphas[idx])

def train(data, cfg, seed, protocol, account, *, trace=False, cached_arrays=None):
    started = time.perf_counter()
    aa = arrays(data) if cached_arrays is None else cached_arrays
    w = np.asarray(data['initial_parameters'], dtype=float).copy()
    psg=cfg.get('psg',{});initialization=None
    if psg.get('public',{}).get('initialization') in ('warm','only'):
        w,initialization=public_fit(data,psg['public'].get('public_l2',.01))
    initial_w=w.copy()
    m = np.zeros_like(w)
    backend = cfg['backend']
    v = np.full_like(w, backend.get('tau', 0.)**2)
    research = cfg.get('research', {})
    clip = research.get('clip_norm', protocol['clip_norm'])
    lam = research.get('l2', 0.)
    gamma = research.get('gamma', 0.)
    floor = research.get('relative_floor', 0.)
    if not (clip > 0 and lam >= 0 and 0 <= gamma <= 1 and 0 <= floor <= 1):
        raise ValueError('Invalid research parameters')
    if gamma and backend['name'] != 'fedadam_paper_aligned':
        raise ValueError('Noise correction is only defined here for FedAdam')
    private = 'record_dp' in cfg
    if private != account['private'] or len(account['sigmas']) != protocol['rounds']:
        raise ValueError('Accounting/configuration mismatch')
    if private and (account['schedule'] != cfg['privacy_schedule'] or account['full_epsilon'] > account['target_epsilon']):
        raise ValueError('Noise schedule/budget mismatch')
    do_clip = private or research.get('clip_only', False)
    counts = np.asarray([data['roles'][f'client_{k}']['reference_count'] for k in range(protocol['clients'])])
    weights = counts/counts.sum()
    local = cfg['local_optimizer']['learning_rate']
    zz = normals(data['dataset'], data.get('outer_repeat', 0), data['outer_fold'], data['inner_fold'],
                 seed, len(w), data.get('study', protocol['study']), protocol['noise_mode'],
                 protocol['rounds'], protocol['clients'])
    b = 0.
    traces, diagnostics, controls, geometries = [], [], [], []
    geometry=psg.get('geometry',{});matrix=None;geometry_state=None
    public_x=features_with_bias(data.get('public_pool',data['roles']['v_ctrl']))
    zero_streak = max_zero = 0
    for ti, sigma in enumerate(account['sigmas']):
        if psg.get('public',{}).get('initialization')=='only':break
        delta = np.zeros_like(w)
        clean = np.zeros_like(w); clipped_mean = np.zeros_like(w)
        nclip = np.zeros(2); nclass = np.zeros(2)
        for k, (count, weight) in enumerate(zip(counts, weights)):
            x, y = aa[f'client_{k}']
            grad = (expit(x @ w)-y)[:, None]*x
            norms = np.linalg.norm(grad, axis=1)
            clipped = grad/np.maximum(1, norms/clip)[:, None] if do_clip else grad
            noise = zz[ti, k]*sigma*clip if private else 0.
            delta += weight*(-local*(clipped.sum(axis=0)+noise)/count)
            clean += weight*grad.sum(axis=0)/count
            clipped_mean += weight*clipped.sum(axis=0)/count
            for label in (0, 1):
                nclass[label] += np.sum(y == label)
                nclip[label] += np.sum((y == label) & (norms > clip)) if do_clip else 0
        regularizer = w.copy(); regularizer[-1] = 0.
        if 'l2_factors' in data:regularizer*=np.asarray(data['l2_factors'])
        delta -= local*lam*regularizer
        proposal, next_m, next_v = server_update(w, delta, m, v, backend)
        variance = float(np.sum((weights*local*clip*sigma/counts)**2)) if private else 0.
        b = backend.get('beta2', 0.)*b + (1-backend.get('beta2', 0.))*variance
        floor_fraction = 0.
        if gamma:
            corrected = np.maximum(next_v-gamma*b, floor*next_v)
            floor_fraction = float(np.mean(next_v-gamma*b <= floor*next_v))
            proposal = w + backend['server_learning_rate']*next_m/(np.sqrt(corrected)+backend['tau'])
        if geometry:
            refresh=geometry.get('refresh',5)
            if matrix is None or (refresh>0 and ti%refresh==0):matrix,geometry_state=curvature(public_x,w,geometry)
            parent_direction=proposal-w
            adjusted,gdiag=transform(parent_direction,matrix,geometry.get('length','preserve'))
            gdiag.update(round=ti+1,**geometry_state)
            public_gradient=public_x.T@(expit(public_x@w)-np.asarray(data.get('public_pool',data['roles']['v_ctrl'])['labels']))/len(public_x)
            gdiag.update(parent_first_order=float(public_gradient@parent_direction),adjusted_first_order=float(public_gradient@adjusted))
            geometries.append(gdiag);proposal=w+adjusted
        a = 1.
        rule = cfg.get('control_rule')
        queried = bool(rule and (ti+1) % rule['query_every_rounds'] == 0)
        if queried:
            if psg.get('line'):
                a,detail=line_search(w,proposal,*aa['v_ctrl'],cfg);controls.append(dict(round=ti+1,**detail))
            else:a = choose_alpha(w, proposal, *aa['v_ctrl'], cfg)
        updated = w+a*(proposal-w)
        if not all(np.isfinite(z).all() for z in (updated, next_m, next_v)):
            raise FloatingPointError('Non-finite model/moment')
        denom = np.linalg.norm(clean)*np.linalg.norm(clipped_mean)
        zero_streak = zero_streak+1 if a == 0 else 0
        max_zero = max(max_zero, zero_streak)
        diagnostics.append([a, float(np.linalg.norm(proposal-w)), float(np.linalg.norm(updated-w)),
            float(nclip.sum()/nclass.sum()), float(nclip[0]/nclass[0]), float(nclip[1]/nclass[1]),
            float(np.dot(clean, clipped_mean)/denom) if denom else None, variance, b,
            float(np.median(b/np.maximum(next_v, np.finfo(float).tiny))), floor_fraction, queried])
        if trace:
            traces.append(dict(round=ti+1, parameters_before=w.tolist(), aggregate_delta=delta.tolist(),
                proposal=proposal.tolist(), first_after=next_m.tolist(), second_after=next_v.tolist(),
                parameters_after=updated.tolist(), alpha=a))
        w, m, v = updated, next_m, next_v
    threshold = sensitivity_threshold(aa['v_sel'][1], expit(aa['v_sel'][0] @ w))
    x_eval, y_eval = aa[data['evaluation_role']]
    p = expit(x_eval @ w)
    logits=x_eval@w;stable=np.logaddexp(0,logits)-y_eval*logits
    mm=metrics(y_eval,p,threshold['threshold'])
    mm.update(stable_log_loss=float(np.mean(stable)),negative_loss=float(np.mean(stable[y_eval==0])),positive_loss=float(np.mean(stable[y_eval==1])))
    return dict(parameters=w.tolist(), threshold=threshold['threshold'],
                threshold_feasible=threshold['feasible'], probabilities=p.tolist(),
                metrics=mm, diagnostics=diagnostics,logits=logits.tolist(),record_losses=stable.tolist(),
                row_ids=data['roles'][data['evaluation_role']]['row_ids'],group_ids=data['roles'][data['evaluation_role']]['group_ids'],
                labels=y_eval.tolist(),initial_parameters=initial_w.tolist(),initialization=initialization,
                public_views=data.get('public_views'),control_trace=controls,geometry_trace=geometries,
                diagnostic_columns=['alpha','proposal_norm','accepted_norm','clip_fraction','clip_negative',
                    'clip_positive','gradient_cosine','noise_variance','moment_noise','noise_moment_ratio',
                    'floor_fraction','queried'], max_zero_streak=max_zero,
                round_trace=traces, elapsed_seconds=time.perf_counter()-started)

def calibrate(data, result, strength):
    w = np.asarray(result['parameters'])
    x, y = arrays(data)['v_sel']; z = x @ w
    def objective(ab):
        a, b = ab; score = a*z+b; residual = expit(score)-y
        val = np.mean(np.logaddexp(0, score)-y*score)+strength*((a-1)**2+b*b)
        jac = [np.mean(residual*z)+2*strength*(a-1), np.mean(residual)+2*strength*b]
        return float(val), np.asarray(jac)
    fit = minimize(objective, [1., 0.], jac=True, method='L-BFGS-B',
                   bounds=[(1e-6,100.),(-20.,20.)], options=dict(maxiter=1000, gtol=1e-8, ftol=1e-12))
    success = bool(fit.success and np.isfinite(fit.x).all())
    a, b = fit.x if success else (1., 0.)
    threshold = sensitivity_threshold(y, expit(a*z+b))['threshold']
    xe, ye = arrays(data)[data['evaluation_role']]
    p = expit(a*(xe @ w)+b)
    return dict(status='complete' if success else 'failed_identity_fallback', solver_message=str(fit.message),
                slope=float(a), intercept=float(b), strength=strength, threshold=threshold,
                probabilities=p.tolist(), metrics=metrics(ye,p,threshold))
