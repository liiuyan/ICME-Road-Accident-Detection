"""Pure-Python reference rules: no model access, test-data access or training.

Scores must already use the method's approved eligibility policy. Decisions are
made on actual floats; hex is retained for exact replay, never for rounding.
"""
import math


def _vectors(y, scores, eligible):
    if len(y) == 0 or len(y) != len(scores) or len(y) != len(eligible):
        raise ValueError('Nonempty aligned vectors required')
    if any(v not in (0, 1, False, True) for v in y):
        raise ValueError('Binary labels required')
    if any(not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for v in scores):
        raise ValueError('Finite probability scores required')
    if any(v not in (0, 1, False, True) for v in eligible):
        raise ValueError('Boolean eligibility required')


def metrics(y, prediction):
    if len(y) == 0 or len(y) != len(prediction):
        raise ValueError('Aligned vectors required')
    if any(v not in (0, 1, False, True) for v in list(y) + list(prediction)):
        raise ValueError('Binary values required')
    tp = sum(bool(t) and bool(p) for t, p in zip(y, prediction))
    fp = sum(not t and bool(p) for t, p in zip(y, prediction))
    fn = sum(bool(t) and not p for t, p in zip(y, prediction))
    tn = len(y) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    # Preserve the approved floating arithmetic, including epoch tie behavior.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(n=len(y), TP=tp, TN=tn, FP=fp, FN=fn,
                Precision=precision, Recall=recall, F1=f1)


def predict(scores, eligible, threshold):
    if threshold is None:  # Explicit disabled branch, used only in fixed-FPR analysis.
        return [False] * len(scores)
    return [bool(q) and float(s) >= threshold for s, q in zip(scores, eligible)]


def select_threshold(y, scores, eligible):
    _vectors(y, scores, eligible)
    candidates = sorted(set([math.nextafter(0., 1.), 1.] +
                            [float(s) for s, q in zip(scores, eligible) if q]))
    # Sorted suffix counts replace repeated O(N) prediction scans. Integer counts
    # and Precision -> Recall -> harmonic F1 arithmetic remain the reference's.
    import bisect
    ordered = sorted((float(s), int(t)) for t,s,q in zip(y,scores,eligible) if q)
    ordered_scores = [s for s,t in ordered]
    suffix = [0] * (len(ordered)+1)
    for i in range(len(ordered)-1,-1,-1): suffix[i] = suffix[i+1]+ordered[i][1]
    positives=sum(y)
    rows = []
    for threshold in candidates:
        j=bisect.bisect_left(ordered_scores,threshold)
        tp=suffix[j];fp=len(ordered)-j-tp;fn=positives-tp;tn=len(y)-tp-fp-fn
        precision=tp/(tp+fp) if tp+fp else 0.
        recall=tp/(tp+fn) if tp+fn else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        result=dict(n=len(y),TP=tp,TN=tn,FP=fp,FN=fn,Precision=precision,Recall=recall,F1=f1)
        rows.append((result['F1'], result['Recall'], result['Precision'], -threshold, threshold, result))
    chosen = max(rows, key=lambda row: row[:4])
    return dict(threshold=chosen[4], threshold_hex=chosen[4].hex(), metrics=chosen[5])


def select_epoch(records):
    if not records or len({r['epoch'] for r in records}) != len(records):
        raise ValueError('Unique epoch records required')
    return max(records, key=lambda r: (r['metrics']['F1'], r['metrics']['Recall'],
               r['metrics']['Precision'], -r['epoch']))


def select_hpo(records):
    """Require all 4 candidates x 3 paired seeds; select one H for the arm."""
    index = {(r['candidate'], r['seed']): r for r in records}
    expected = {(f'H{h}', s) for h in range(4) for s in range(3)}
    if set(index) != expected or len(records) != 12:
        raise ValueError('Complete four-candidate, three-seed validation required')
    ranking = []
    for h in range(4):
        means = [sum(index[(f'H{h}', s)]['metrics'][m] for s in range(3)) / 3
                 for m in ('F1', 'Recall', 'Precision')]
        ranking.append((*means, -h, f'H{h}'))
    return max(ranking)[-1]


def average_precision(y, scores):
    """Image AP, whole tied score groups, no interpolation; no positive => NA."""
    _vectors(y, scores, [True] * len(y))
    positives = sum(y)
    if positives == 0:
        return None
    groups = {}
    for target, score in zip(y, scores):
        groups.setdefault(float(score), []).append(int(target))
    tp = seen = 0
    ap = 0.
    for score in sorted(groups, reverse=True):
        positive_in_group = sum(groups[score])
        tp += positive_in_group
        seen += len(groups[score])
        ap += (positive_in_group / positives) * (tp / seen)
    return ap


def fixed_fpr(y, scores, eligible, fp_budget, m0=None):
    _vectors(y, scores, eligible)
    base = [False] * len(y) if m0 is None else list(m0)
    if len(base) != len(y): raise ValueError('M0 length mismatch')
    if metrics(y, base)['FP'] > fp_budget:
        return dict(status='UNREACHABLE_M0_FP_FLOOR')
    choices = [None] + sorted(set(float(s) for s, q in zip(scores, eligible) if q))
    valid = []
    for threshold in choices:
        pred = [a or b for a, b in zip(base, predict(scores, eligible, threshold))]
        result = metrics(y, pred)
        if result['FP'] <= fp_budget:
            valid.append((result['Recall'], -result['FP'], math.inf if threshold is None else threshold, threshold, result))
    best = max(valid, key=lambda row: row[:3])
    return dict(status='SELECTED', threshold=best[3], branch_off=best[3] is None, metrics=best[4])


def compare_yolo_hardware(actual, historical, actual_decisions, historical_decisions):
    if len(actual) == 0 or len(actual) != len(historical) or len(actual_decisions) != len(actual) or len(historical_decisions) != len(actual):
        raise ValueError('Align the exact same image IDs before comparing')
    finite = all(math.isfinite(float(v)) for v in list(actual) + list(historical))
    differences = [abs(float(a) - float(b)) for a, b in zip(actual, historical)]
    outside = [i for i, (a, b) in enumerate(zip(actual, historical))
               if not math.isfinite(float(a)) or not math.isfinite(float(b))
               or abs(float(a) - float(b)) > 1e-6 + 1e-5 * abs(float(b))]
    changed = [i for i, (a, b) in enumerate(zip(actual_decisions, historical_decisions)) if a != b]
    return dict(status='PASS_NUMERIC_EXCEPTION' if finite and not outside and not changed else 'REVIEW_REQUIRED',
                atol=1e-6, rtol=1e-5, max_absolute_error=max(differences) if finite else None,
                outside_tolerance_indices=outside, changed_decision_indices=changed)
