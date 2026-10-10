"""Attack outputs and sample identities retained for independent recomputation."""
import math
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from fedsift.experiments.public_information_study.kernel import features_with_bias
from .common import attack_seed, digest

def membership_sample(data):
    rows = []
    for member, names in ((1, [f'client_{k}' for k in range(5)]), (0, [data['evaluation_role']])):
        groups = {}
        for name in names:
            role = data['roles'][name]
            for rid, gid, label, x in zip(role['row_ids'], role['group_ids'], role['labels'], role['features']):
                groups.setdefault(str(gid), (rid, gid, label, x))
        for label in (0, 1):
            part = [dict(row=rid, group=gid, label=y, x=x, member=member)
                    for rid, gid, y, x in groups.values() if y == label]
            part.sort(key=lambda v: digest([attack_seed(data, 'membership'), member, label, v['group']]))
            rows.append(part)
    chosen = []
    for label in (0, 1):
        member, other = rows[label], rows[2 + label]
        count = min(len(member), len(other))
        if count < 6:
            raise ValueError('Membership stratum needs calibration and evaluation groups')
        for part in (member[:count], other[:count]):
            for index, row in enumerate(part):
                chosen.append({**row, 'split': 'calibration' if index % 2 == 0 else 'evaluation'})
    cg = {str(v['group']) for v in chosen if v['split'] == 'calibration'}
    eg = {str(v['group']) for v in chosen if v['split'] == 'evaluation'}
    if cg & eg:
        raise ValueError('Membership calibration/evaluation group overlap')
    return chosen

def attack_metrics(labels, scores, cutoff):
    labels, scores = np.asarray(labels), np.asarray(scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    decision = scores >= cutoff
    operating_tpr = float(decision[labels == 1].mean())
    operating_fpr = float(decision[labels == 0].mean())
    return dict(auroc=float(roc_auc_score(labels, scores)), maximum_advantage=float(np.max(tpr - fpr)),
                tpr_at_fpr_001=float(np.max(tpr[fpr <= .01])), tpr_at_fpr_005=float(np.max(tpr[fpr <= .05])),
                calibrated_tpr=operating_tpr, calibrated_fpr=operating_fpr,
                calibrated_advantage=operating_tpr - operating_fpr,
                balanced_accuracy=float(np.mean(decision == labels)))

def membership(data, parameters, variant):
    sample = membership_sample(data)
    xx = np.column_stack((np.asarray([v['x'] for v in sample]), np.ones(len(sample))))
    yy = np.asarray([v['label'] for v in sample])
    target = np.asarray([v['member'] for v in sample])
    prob = np.clip(expit(xx @ parameters), 1e-7, 1 - 1e-7)
    loss = -(yy * np.log(prob) + (1 - yy) * np.log1p(-prob))
    entropy = -(prob * np.log(prob) + (1 - prob) * np.log1p(-prob))
    confidence = np.where(yy, prob, 1 - prob)
    calibration = np.asarray([v['split'] == 'calibration' for v in sample])
    fitted = None
    if variant == 'loss_threshold':
        score = -loss
    elif variant == 'logistic_confidence_entropy_loss':
        features = np.column_stack((confidence, entropy, loss))
        model = LogisticRegression(solver='liblinear', C=1., random_state=attack_seed(data, 'membership_classifier'), max_iter=1000)
        model.fit(features[calibration], target[calibration])
        score = model.predict_proba(features)[:, 1]
        fitted = dict(coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist(), iterations=model.n_iter_.tolist())
    else:
        raise ValueError('Membership attack variant')
    fpr, tpr, thresholds = roc_curve(target[calibration], score[calibration])
    # The leading infinite threshold represents the empty decision region.
    eligible = np.flatnonzero(np.isfinite(thresholds))
    best = int(eligible[np.argmax((tpr - fpr)[eligible])])
    cutoff = float(thresholds[best])
    evaluation = ~calibration
    return dict(metrics=attack_metrics(target[evaluation], score[evaluation], cutoff),
                attack=variant, cutoff=cutoff, fitted_attack=fitted,
                sample=[{k: v for k, v in row.items() if k != 'x'} for row in sample],
                scores=score.tolist(), probabilities=prob.tolist(), confidence=confidence.tolist(),
                entropy=entropy.tolist(), losses=loss.tolist(), members=target.tolist(),
                evaluation_mask=evaluation.tolist(), calibration_groups=sorted({str(v['group']) for v in sample if v['split'] == 'calibration'}),
                evaluation_groups=sorted({str(v['group']) for v in sample if v['split'] == 'evaluation'}))

def reconstruction(data, parameters, count=32, restarts=3, steps=200):
    role = data['roles'][data['evaluation_role']]
    order = sorted(range(len(role['row_ids'])), key=lambda i: digest([attack_seed(data, 'reconstruction_records'), role['group_ids'][i], role['row_ids'][i]]))[:count]
    truth = np.asarray(role['features'])[order]
    pool = np.asarray(data['public_pool']['features'])
    low, high = np.min(pool, axis=0), np.max(pool, axis=0)
    span = np.maximum(high - low, 1e-8)
    center = np.mean((pool - low) / span, axis=0)
    w = np.asarray(parameters)
    targets = expit(truth @ w[:-1] + w[-1])
    best_error = np.full(len(order), np.inf)
    best = np.zeros_like(truth)
    rng = np.random.default_rng(attack_seed(data, 'reconstruction_initialization'))
    for _ in range(restarts):
        z = rng.normal(size=truth.shape)
        first, second = np.zeros_like(z), np.zeros_like(z)
        for t in range(1, steps + 1):
            q = expit(z)
            guess = low + span * q
            p = expit(guess @ w[:-1] + w[-1])
            gradient = (2 * (p - targets) * p * (1 - p))[:, None] * w[:-1] * span * q * (1 - q)
            gradient += (2e-5 / truth.shape[1]) * (q - center) * q * (1 - q)
            first = .9 * first + .1 * gradient
            second = .999 * second + .001 * gradient ** 2
            z -= .08 * (first / (1 - .9 ** t)) / (np.sqrt(second / (1 - .999 ** t)) + 1e-8)
        guess = low + span * expit(z)
        error = np.abs(expit(guess @ w[:-1] + w[-1]) - targets)
        better = error < best_error
        best[better], best_error[better] = guess[better], error[better]
    mae = np.mean(np.abs(best - truth) / span, axis=1)
    correlations = []
    for j in range(truth.shape[1]):
        if np.std(truth[:, j]) > 0 and np.std(best[:, j]) > 0:
            correlations.append(float(np.corrcoef(truth[:, j], best[:, j])[0, 1]))
    discrete = [j for j in range(pool.shape[1]) if len(np.unique(pool[:, j])) <= 20]
    categorical_accuracy = None
    if discrete:
        correct = []
        for j in discrete:
            support = np.unique(pool[:, j])
            recovered = support[np.argmin(np.abs(best[:, j, None] - support), axis=1)]
            correct.extend(np.isclose(recovered, truth[:, j], atol=1e-8).tolist())
        categorical_accuracy = float(np.mean(correct))
    metrics = dict(normalized_mae=float(np.mean(mae)), mean_feature_correlation=float(np.mean(correlations)) if correlations else None,
                   categorical_accuracy=categorical_accuracy, mean_probability_error=float(np.mean(best_error)),
                   optimization_failure_rate=float(np.mean(best_error > .001)),
                   target_outside_public_range_fraction=float(np.mean((truth < low) | (truth > high))))
    return dict(metrics=metrics, attacker_access='model_parameters_and_target_prediction',
                prior_source='public_control_features', low=low.tolist(), high=high.tolist(),
                center=center.tolist(), discrete_features=discrete, record_ids=[role['row_ids'][i] for i in order],
                group_ids=[role['group_ids'][i] for i in order], truth=truth.tolist(), reconstructed=best.tolist(),
                target_probabilities=targets.tolist(), probability_errors=best_error.tolist(), per_record_mae=mae.tolist(),
                restarts=restarts, steps=steps, learning_rate=.08)
