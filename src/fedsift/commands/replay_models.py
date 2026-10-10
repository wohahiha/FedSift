"""Rebuild published final-model inputs and predictions from a review bundle."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

from fedsift.dataset_registry import load_registered_dataset
from fedsift.experiment_io import verify_release_sources
from fedsift.modeling import InitializationDomain, build_fixed_model, extract_model_state
from fedsift.paths import RESOURCE_ROOT
from fedsift.preprocessing import PIMA_ZERO_AS_MISSING, _fit_parameters, _transform_matrix
from fedsift.record_io import digest, read, save
from fedsift.benchmark_metrics import metrics
from fedsift.experiments.public_information_study import data as public_data
from fedsift.experiments.public_information_study.kernel import train
from fedsift.experiments.model_validation.attack_kernel import train as clean_train


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def rebuild_inputs(bundle, protocol):
    rebuilt, raw = {}, {}
    for dataset in ('pima', 'debrecen'):
        rows = load_registered_dataset(RESOURCE_ROOT, 'retinopathy' if dataset == 'debrecen' else dataset)
        raw[dataset] = dict(feature_names=list(rows.feature_names), rows=[
            dict(row_id=rid, x=[None if np.isnan(float(v)) else float(v) for v in features], y=label)
            for rid, features, label in zip(rows.row_ids, rows.features, rows.labels)])
        labels = dict(zip(rows.row_ids, rows.labels))
        for key, reference in bundle['data'].items():
            if reference['dataset'] != dataset:
                continue
            _, repeat, fold = key.split('/')
            study = protocol['study'] + '/confirmation/' + dataset
            parameters = _fit_parameters(rows, reference['roles']['v_ctrl']['row_ids'],
                zero_missing=set(PIMA_ZERO_AS_MISSING) if dataset == 'pima' else set())
            if parameters != reference['preprocessing']['feature_parameters']:
                raise ValueError('Public preprocessing must match the published parameters: ' + key)
            domain = InitializationDomain(study_id=study, outer_repeat=int(repeat), outer_fold=int(fold),
                client_id='server', model_role='global_screening_model')
            state = extract_model_state(build_fixed_model('logistic_screening', len(rows.feature_names),
                initialization_seed=protocol['initialization_seed'], initialization_domain=domain))
            roles = copy.deepcopy(reference['roles'])
            for name, role in roles.items():
                if role['labels'] != [labels[rid] for rid in role['row_ids']]:
                    raise ValueError('Published labels must match raw data: ' + key)
                role['features'] = list(_transform_matrix(rows, role['row_ids'], parameters))
                if name.startswith('client_'):
                    role['reference_count'] = len(role['labels'])
            rebuilt[key] = dict(dataset=dataset, study=study, outer_repeat=int(repeat), outer_fold=int(fold),
                inner_fold=-1, roles=roles, preprocessing=reference['preprocessing'],
                evaluation_role=reference['evaluation_role'],
                initial_parameters=state['output.weight'].flatten().tolist() + state['output.bias'].tolist())
    return rebuilt, raw


def replay(records_path, protocol_path, output, *, absolute_tolerance=1e-12, retrain=False):
    started = time.time()
    source = verify_release_sources()
    if not np.isfinite(absolute_tolerance) or absolute_tolerance <= 0:
        raise ValueError('Use a positive finite absolute tolerance')
    contract = json.loads((RESOURCE_ROOT / 'contracts/reference_models.json').read_text())
    if file_hash(records_path) != contract['records_sha256'] or file_hash(protocol_path) != contract['protocol_sha256']:
        raise ValueError('Reference inputs must match the published complete bundle')
    protocol = read(protocol_path)
    with gzip.open(records_path, 'rt', encoding='utf-8') as stream:
        bundle = json.load(stream)
    if bundle['source_digest'] != contract['recorded_source_digest']:
        raise ValueError('Published source identity must match the registered bundle')
    inputs, raw = rebuild_inputs(bundle, protocol)
    accounts = {**bundle['accounts'], **{digest(value):value for value in bundle['accounts'].values()}}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    maximum = 0.
    results = []
    model_count = 0
    metric_count = 0
    targets = [('clean', r) for r in bundle['records'] if r['link']['kind'] == 'clean_replay']
    targets += [('predictive', r) for r in bundle['predictive']]
    original_raw = public_data.raw
    public_data.raw = lambda dataset: raw[dataset]
    try:
        for index, (kind, record) in enumerate(targets, 1):
            link, binding, expected = record['link'], record['binding'], record['result']
            key = '/'.join(link['scope'].split('/')[:3])
            cfg = binding['config'] if isinstance(binding['config'], dict) else bundle['configs'][link['config_id']]
            bound_config = digest(binding['config']) if isinstance(binding['config'], dict) else binding['config']
            if digest(cfg) != bound_config or digest(cfg) != link['config_id']:
                raise ValueError('Configuration and dataset must match the saved record')
            if bundle['data'][key]['digest'] != binding['data'] or link['seed'] != binding['seed']:
                raise ValueError('Data and random stream must match the saved record')
            data = public_data.materialize(inputs[key], cfg.get('psg', {}).get('public'), binding.get('partition', 0))
            if retrain:
                account = accounts[binding['account']]
                actual = (clean_train if kind == 'clean' else train)(data, cfg, link['seed'], protocol, account)
            else:
                role = data['roles'][data['evaluation_role']]
                actual = dict(probabilities=expected['probabilities'], threshold=expected['threshold'],
                              labels=role['labels'], row_ids=role['row_ids'], group_ids=role['group_ids'])
                if 'parameters' in expected:
                    weights = np.asarray(expected['parameters'])
                    matrix = np.column_stack((np.asarray(role['features'], dtype=float), np.ones(len(role['labels']))))
                    logits = matrix @ weights
                    actual['probabilities'] = expit(logits).tolist()
                    model_count += 1
                actual['metrics'] = metrics(actual['labels'], actual['probabilities'], actual['threshold'])
                if 'parameters' in expected:
                    labels = np.asarray(actual['labels'])
                    losses = np.logaddexp(0, logits) - labels*logits
                    actual['metrics'].update(stable_log_loss=float(np.mean(losses)),
                        negative_loss=float(np.mean(losses[labels == 0])), positive_loss=float(np.mean(losses[labels == 1])))
            differences = {}
            for name in ('probabilities', 'parameters'):
                if name in expected and name in actual:
                    differences[name] = float(np.max(np.abs(np.asarray(actual[name]) - expected[name])))
            for name, value in expected['metrics'].items():
                if value is not None and name in actual['metrics']:
                    differences['metric_' + name] = abs(actual['metrics'][name] - value)
                    metric_count += 1
            error = max(differences.values())
            maximum = max(maximum, error)
            if error > absolute_tolerance or actual['threshold'] != expected['threshold']:
                raise ValueError('Model reconstruction differs: ' + link['scope'] + ': ' + str(differences))
            if any(actual[k] != expected[k] for k in ('row_ids', 'group_ids', 'labels')):
                raise ValueError('Evaluation memberships must match the saved record')
            results.append(dict(uid=link['uid'], scope=link['scope'], kind=kind, maximum_absolute_error=error,
                checked_fields=list(differences), preserved_metrics=[name for name in expected['metrics'] if name not in actual['metrics']]))
            if index % 100 == 0 or index == len(targets):
                print(json.dumps(dict(verified=index,total=len(targets),maximum_absolute_error=maximum)),flush=True)
                save(output / 'progress.json',dict(verified=index,total=len(targets),maximum_absolute_error=maximum))
    finally:
        public_data.raw = original_raw
    summary = dict(status='passed', mode='training' if retrain else 'saved_results',
        reconstructed_inputs=len(inputs), clean_models=sum(k=='clean' for k,_ in targets),
        predictive_models=sum(k=='predictive' for k,_ in targets), maximum_absolute_error=maximum,
        saved_models_evaluated=model_count, metrics_recomputed=metric_count,
        absolute_tolerance=absolute_tolerance, source=source, records_sha256=contract['records_sha256'],seconds=time.time()-started)
    save(output / 'model_checks.json', results)
    save(output / 'reproduction.json', summary)
    print(json.dumps(summary),flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog='fedsift replay-models')
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--absolute-tolerance',type=float,default=1e-12)
    parser.add_argument('--retrain', action='store_true', help='Retrain models and compare with the saved results')
    args = parser.parse_args(argv)
    return replay(args.records,args.protocol,args.output,absolute_tolerance=args.absolute_tolerance,retrain=args.retrain)
