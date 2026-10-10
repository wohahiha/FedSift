"""Reference logistic training for numerical trajectory validation."""

from dataclasses import asdict
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, log_ndtr

from fedsift.control_rule import (
    ControlDecisionScope, ControlEvidenceBinding, decide_fedsift, decide_public_argmin,
)
from fedsift.privacy_accounting import (
    PoissonDPStage, account_poisson_dpsgd, calibrate_two_phase_noise,
)

from .record_io import digest
from .benchmark_metrics import sensitivity_threshold


def features_with_bias(role, feature_count=None):
    matrix = np.asarray(role['features'], dtype=np.float64)
    if not len(matrix) and feature_count is not None:
        matrix = np.empty((0, feature_count), dtype=np.float64)
    return np.column_stack((matrix, np.ones(len(matrix))))


def analytic_epsilon(sigmas, delta):
    mu = float(np.sqrt(np.sum(1 / np.square(sigmas))))

    def residual(epsilon):
        a = log_ndtr(-epsilon / mu + mu / 2)
        b = epsilon + log_ndtr(-epsilon / mu - mu / 2)
        return float(np.exp(a) * -np.expm1(b - a) - delta)

    upper = 1.0
    while residual(upper) > 0:
        upper *= 2
    return float(brentq(residual, 0, upper, xtol=1e-12))


def calibrate_schedule(protocol, epsilon, schedule):
    rounds = protocol['rounds']
    if schedule is None:
        return {'private': False, 'sigmas': [0.0] * rounds, 'full_epsilon': None,
                'steps': 0, 'target_epsilon': None}
    if schedule['kind'] == 'uniform':
        boundary, factors = 1, (1.0, 1.0)
    elif schedule['kind'] == 'two_phase_time':
        boundary = math.ceil(rounds * schedule['saving_round_fraction'])
        factors = (schedule['saving_sigma_factor'], schedule['spending_sigma_factor'])
    else:
        raise ValueError('Unknown privacy schedule')
    if not 1 <= boundary < rounds or protocol['sample_rate'] != 1.0:
        raise ValueError('Expected a complete full-batch schedule with two nonempty phases')
    kwargs = dict(delta=protocol['delta'], eps_error=protocol['epsilon_error'],
                  delta_error=protocol['delta_error'])
    result = calibrate_two_phase_noise(
        sample_rate=1.0, total_steps=rounds, phase_one_steps=boundary,
        phase_one_factor=factors[0], phase_two_factor=factors[1],
        target_epsilon=epsilon, **kwargs)
    sigmas = [result.base_noise_multiplier * factors[int(t >= boundary)] for t in range(rounds)]
    stages = [PoissonDPStage('saving', 1.0, sigmas[0], boundary),
              PoissonDPStage('spending', 1.0, sigmas[-1], rounds - boundary)]
    full = account_poisson_dpsgd(stages, **kwargs)
    analytic = analytic_epsilon(sigmas, protocol['delta'])
    if full.epsilon_prv_upper > epsilon or abs(full.epsilon_prv_upper - analytic) > 0.02:
        raise ValueError('Privacy calibration failed independent verification')
    return {'private': True, 'sigmas': sigmas, 'full_epsilon': full.epsilon_prv_upper,
            'analytic_epsilon': analytic, 'target_epsilon': epsilon, 'delta': protocol['delta'],
            'sample_rate': 1.0, 'steps': rounds, 'calibration': asdict(result),
            'full_report': asdict(full), 'schedule': schedule}


def per_record_gradient(features, labels, parameters):
    return (expit(features @ parameters) - labels)[:, None] * features


def private_client_update(matrix, labels, parameters, count, local_lr, clip_norm, noise):
    gradient = per_record_gradient(matrix, labels, parameters)
    norms = np.linalg.norm(gradient, axis=1)
    clipped = gradient / np.maximum(1, norms / clip_norm)[:, None]
    private_mean = (clipped.sum(axis=0) + noise) / count
    update = -local_lr * private_mean
    return update, {'clip_fraction': float(np.mean(norms > clip_norm)) if len(norms) else 0.0,
                    'mean_gradient_norm': float(norms.mean()) if len(norms) else 0.0,
                    'max_gradient_norm': float(norms.max()) if len(norms) else 0.0,
                    'clip_bias_bound': float(np.maximum(norms - clip_norm, 0).mean()) if len(norms) else 0.0,
                    'noisy_update_norm': float(np.linalg.norm(update))}


def server_update(parameters, delta, first_moment, second_moment, backend):
    name = backend['name']
    if name == 'weighted_average':
        return parameters + delta, first_moment, second_moment
    first = backend['beta1'] * first_moment + (1 - backend['beta1']) * delta
    if name == 'fedyogi_paper_aligned':
        second = second_moment - (1 - backend['beta2']) * delta**2 * np.sign(second_moment - delta**2)
    elif name == 'fedadam_paper_aligned':
        second = backend['beta2'] * second_moment + (1 - backend['beta2']) * delta**2
    else:
        raise ValueError('Unknown server backend')
    if np.any(second < 0):
        raise ValueError('Negative second moment')
    proposal = parameters + backend['server_learning_rate'] * first / (np.sqrt(second) + backend['tau'])
    return proposal, first, second


def candidate_table(parameters, proposal, matrix, labels, alphas):
    table = []
    for order, alpha in enumerate(alphas):
        probabilities = expit(matrix @ (parameters + alpha * (proposal - parameters)))
        clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
        losses = [-math.log(p) if y else -math.log1p(-p) for p, y in zip(clipped, labels)]
        table.append({'order': order, 'alpha': alpha, 'probability': probabilities.tolist(),
                      'per_record_log_loss': losses,
                      'mean_log_loss': math.fsum(losses) / len(losses) if losses else None})
    return table


def online_step(parameters, proposal, control, config, scope, binding):
    rule = config['control_rule']
    table = candidate_table(parameters, proposal, features_with_bias(control), control['labels'],
                            rule['step_candidates'])
    common = dict(scope=scope, binding=binding, row_ids=control['row_ids'], labels=control['labels'],
                  candidate_table=table, expected_alphas=tuple(rule['step_candidates']))
    if rule['name'] == 'fedsift_supported_override':
        receipt = decide_fedsift(**common, safety_margin_z=config['sift']['safety_margin_z'],
                                 minimum_control_improvement=config['sift']['minimum_control_improvement'])
    elif rule['name'] == 'public_argmin_mean_logloss':
        receipt = decide_public_argmin(**common)
    else:
        raise ValueError('Unknown online rule')
    return float.fromhex(receipt['selected_alpha_hex']), receipt


def noise_vector(inputs, seed, client, server_round, dimension, sigma, clip_norm):
    stream = digest([inputs['dataset'], inputs['outer_fold'], inputs['inner_fold'], seed,
                     client, server_round, 'gaussian_noise'])
    return np.random.default_rng(int(stream[:16], 16)).normal(size=dimension) * sigma * clip_norm


def control_context(inputs, config, protocol, seed, server_round, parameters, proposal):
    scope = ControlDecisionScope(protocol['study'], inputs['dataset'], 0, inputs['outer_fold'],
                                 seed, digest(config), server_round,
                                 server_round // config['control_rule']['query_every_rounds'])
    binding = ControlEvidenceBinding(
        digest(inputs['roles']['v_ctrl']['row_ids']), digest(inputs['preprocessing']),
        digest({'model': 'logistic_screening', 'initial': inputs['initial_parameters']}),
        digest(config), digest(parameters.tolist()), digest((proposal - parameters).tolist()))
    return scope, binding


def train(inputs, config, seed, protocol, accounting):
    started = time.perf_counter()
    expected = {f'client_{k}' for k in range(protocol['clients'])} | {'v_ctrl', 'v_sel'}
    if set(inputs['roles']) != expected or protocol['sample_rate'] != 1:
        raise ValueError('Training requires only registered training and auxiliary roles')
    roles = inputs['roles']
    seen_rows, seen_groups = set(), set()
    for name, role in roles.items():
        if not set(role['labels']) <= {0, 1} or len(role['row_ids']) != len(role['labels']):
            raise ValueError('Invalid role labels or membership')
        if name.startswith('client_'):
            count = role['reference_count']
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0 or len(role['labels']) > count:
                raise ValueError('Invalid immutable client reference count')
        elif set(role['labels']) != {0, 1}:
            raise ValueError('Formal auxiliary roles must contain both classes')
        if seen_rows.intersection(role['row_ids']) or seen_groups.intersection(role['group_ids']):
            raise ValueError('Training roles overlap')
        seen_rows.update(role['row_ids'])
        seen_groups.update(role['group_ids'])
    clients = [roles[f'client_{k}'] for k in range(protocol['clients'])]
    parameters = np.asarray(inputs['initial_parameters'], dtype=np.float64).copy()
    matrices = [features_with_bias(role, len(parameters) - 1) for role in clients]
    labels = [np.asarray(role['labels']) for role in clients]
    counts = np.asarray([role['reference_count'] for role in clients])
    weights = counts / counts.sum()
    backend = config['backend']
    local_lr = config['local_optimizer']['learning_rate']
    first = np.zeros_like(parameters)
    second = np.full_like(parameters, backend.get('tau', 0.0)**2)
    private = 'record_dp' in config
    if private != accounting['private'] or len(accounting['sigmas']) != protocol['rounds']:
        raise ValueError('Accounting does not match the training configuration')
    if private and (accounting['schedule'] != config['privacy_schedule'] or
                    accounting['full_epsilon'] > accounting['target_epsilon']):
        raise ValueError('Privacy schedule or budget mismatch')
    rounds, client_trace, controls = [], [], []
    for t, sigma in enumerate(accounting['sigmas'], 1):
        delta = np.zeros_like(parameters)
        for k, (matrix, y, count, weight) in enumerate(zip(matrices, labels, counts, weights)):
            if private:
                noise = noise_vector(inputs, seed, k, t, len(parameters), sigma, protocol['clip_norm'])
                update, diagnostic = private_client_update(matrix, y, parameters, count, local_lr,
                                                           protocol['clip_norm'], noise)
            else:
                update = -local_lr * per_record_gradient(matrix, y, parameters).sum(axis=0) / count
                diagnostic = {'update_norm': float(np.linalg.norm(update))}
            delta += weight * update
            client_trace.append({'round': t, 'client': k, 'reference_count': int(count),
                                 'weight': float(weight), 'noise_multiplier': sigma,
                                 'query_count': t if private else 0, **diagnostic})
        proposal, next_first, next_second = server_update(parameters, delta, first, second, backend)
        alpha = 1.0
        rule = config.get('control_rule')
        if rule and t % rule['query_every_rounds'] == 0:
            scope, binding = control_context(inputs, config, protocol, seed, t, parameters, proposal)
            alpha, receipt = online_step(parameters, proposal, roles['v_ctrl'], config, scope, binding)
            controls.append({'round': t, 'alpha': alpha, 'receipt': receipt})
        updated = parameters + alpha * (proposal - parameters)
        if not all(np.isfinite(v).all() for v in (updated, next_first, next_second)):
            raise FloatingPointError('Non-finite training state')
        rounds.append({'round': t, 'noise_multiplier': sigma, 'parameters_before': parameters.tolist(),
                       'aggregate_delta': delta.tolist(), 'proposal': proposal.tolist(),
                       'first_before': first.tolist(), 'second_before': second.tolist(),
                       'first_after': next_first.tolist(), 'second_after': next_second.tolist(),
                       'parameters_after': updated.tolist(), 'alpha': alpha})
        parameters, first, second = updated, next_first, next_second
    selection = roles['v_sel']
    threshold = sensitivity_threshold(selection['labels'], expit(features_with_bias(selection) @ parameters))
    return {'parameters': parameters.tolist(), 'parameter_sha256': digest(parameters.tolist()),
            'selected_round': protocol['rounds'], 'threshold': threshold, 'round_trace': rounds,
            'client_trace': client_trace, 'control_actions': controls, 'accounting': accounting,
            'elapsed_seconds': time.perf_counter() - started}


def training_inputs(data):
    inputs = {key: data[key] for key in ('dataset', 'outer_fold', 'inner_fold',
                                        'initial_parameters', 'preprocessing')}
    inputs['roles'] = {role: table for role, table in data['roles'].items()
                      if role != data['evaluation_role']}
    return inputs


def schedule_key(parameters, epsilon):
    return digest({'schedule': parameters.get('privacy_schedule'), 'epsilon': epsilon})
