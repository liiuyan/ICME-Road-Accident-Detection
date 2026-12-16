"""Write predictions with both threshold representations and their checkpoint hashes."""
import csv
import os
from pathlib import Path

from cvpr_exp.evaluation_rules import average_precision, metrics

from heads import JOINT, final_prediction


PREDICTION_FIELDS = (
    'seed', 'split', 'method', 'image_id', 'image_key', 'image_sha256', 'label',
    'candidate_count', 'q', 's0', 's0_hex', 'tau0', 'tau0_hex', 'pred_M0',
    'score', 'score_hex', 'eligible', 'threshold', 'threshold_hex', 'pred_branch',
    'prediction', 'detector_sha256', 'head_sha256',
)


def prediction_rows(name, seed, split, rows, probabilities=None, eligibility=None, threshold=None,
                    head_sha=None, labels=None, *, cfg):
    tau0 = float.fromhex(cfg['threshold_hex'])
    if name == 'M0':
        probabilities = [r['s0'] for r in rows]
        eligibility = [r['q'] for r in rows]
        threshold = tau0
    if labels is None:
        labels = [r['label'] for r in rows]
    assert len(rows) == len(probabilities) == len(eligibility) == len(labels)
    result = []
    for row, s, gate, label in zip(rows, probabilities, eligibility, labels):
        original = row['q'] and row['s0'] >= tau0
        result.append(dict(
            seed=seed, split=split, method=name, image_id=row['image_id'], image_key=row['image_key'],
            image_sha256=row['image_sha256'], label=label, candidate_count=row['candidate_count'], q=row['q'],
            s0=row['s0'], s0_hex=row['s0'].hex(), tau0=tau0, tau0_hex=tau0.hex(), pred_M0=original,
            score=s, score_hex=s.hex(), eligible=gate, threshold=threshold, threshold_hex=threshold.hex(),
            pred_branch=bool(gate) and s >= threshold,
            prediction=final_prediction(name, original, s, gate, threshold), detector_sha256=cfg['checkpoint_sha256'],
            head_sha256=head_sha,
        ))
    return result


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.partial')
    with pending.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def summarize(rows):
    label = [r['label'] for r in rows]
    predictions = [r['prediction'] for r in rows]
    baseline = [r['pred_M0'] for r in rows]
    measured = metrics(label, predictions)
    base = metrics(label, baseline)
    changes = {
        'corrected_FN': sum(y and not b and p for y, b, p in zip(label, baseline, predictions)),
        'new_FN': sum(y and b and not p for y, b, p in zip(label, baseline, predictions)),
        'corrected_FP': sum(not y and b and not p for y, b, p in zip(label, baseline, predictions)),
        'new_FP': sum(not y and not b and p for y, b, p in zip(label, baseline, predictions)),
    }
    assert measured['FN'] == base['FN'] - changes['corrected_FN'] + changes['new_FN']
    assert measured['FP'] == base['FP'] - changes['corrected_FP'] + changes['new_FP']
    if rows[0]['method'] in JOINT:
        assert not changes['new_FN'] and not changes['corrected_FP']
    return dict(**measured, Accuracy=(measured['TP'] + measured['TN']) / measured['n'],
                AP=None if rows[0]['method'] in JOINT else average_precision(label, [r['score'] for r in rows]),
                delta_F1_pp=100 * (measured['F1'] - base['F1']), **changes)
