"""Frozen training calculation with explicit single-client attack hooks.

The clean branch is audited against fedsift.experiments.public_information_study.kernel.train before admission.
"""
import math
import time
import numpy as np
from scipy.special import expit
from fedsift.experiments.public_information_study.kernel import arrays, normals, server_update, choose_alpha, features_with_bias
from fedsift.experiments.public_information_study.mechanisms import public_fit, curvature, transform, line_search
from fedsift.benchmark_metrics import sensitivity_threshold, metrics

def train(data, cfg, seed, protocol, account, *, trace=False, cached_arrays=None, attack=None):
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
            if attack and attack['kind'] == 'label_flip' and k == attack['client']:
                y = 1-y
            grad = (expit(x @ w)-y)[:, None]*x
            norms = np.linalg.norm(grad, axis=1)
            clipped = grad/np.maximum(1, norms/clip)[:, None] if do_clip else grad
            noise = zz[ti, k]*sigma*clip if private else 0.
            message = -local*(clipped.sum(axis=0)+noise)/count
            if attack and attack['kind'] == 'sign_flip' and k == attack['client']:
                message = -3.0*message
            delta += weight*message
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
