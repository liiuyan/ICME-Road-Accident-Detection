"""Protocol 2026-09-18-v4: exact image-level selection, independent of AP."""
import math
from fractions import Fraction


def confusion(labels, scores, threshold):
    """Count original images; accident detector category zero is not y_true."""
    assert threshold > 0 and len(labels) == len(scores) and len(labels)
    tp = tn = fp = fn = 0
    for y, score in zip(labels, scores):
        assert y in (0, 1) and math.isfinite(score) and 0 <= score <= 1
        pred = score >= threshold
        tp += int(y == 1 and pred)
        fn += int(y == 1 and not pred)
        fp += int(y == 0 and pred)
        tn += int(y == 0 and not pred)
    denom = 2 * tp + fp + fn
    return dict(TP=tp, TN=tn, FP=fp, FN=fn, n=len(labels), positive=tp+fn,
                negative=tn+fp, Precision=tp/(tp+fp) if tp+fp else 0.0,
                Recall=tp/(tp+fn) if tp+fn else 0.0,
                F1=2*tp/denom if denom else 0.0,
                f1_numerator=2*tp, f1_denominator=denom or 1)


def exact_f1(result):
    return Fraction(result['f1_numerator'], result['f1_denominator'])


def choose_threshold(labels, scores, floor=0.001):
    """Same-snapshot ties: exact F1, fewer FP, then larger float64 threshold."""
    assert all(s == 0 or s >= floor for s in scores), 'hidden/inconsistent score filtering'
    candidates = sorted({floor, *(s for s in scores if s > 0),
                         math.nextafter(max(floor, max(scores)), math.inf)})
    best = None
    for threshold in candidates:
        result = dict(threshold=threshold, threshold_hex=threshold.hex(),
                      **confusion(labels, scores, threshold))
        key = (exact_f1(result), -result['FP'], threshold)
        if best is None or key > best[0]:
            best = key, result
    return dict(best[1], candidate_count=len(candidates), threshold_dtype='float64')


def improves(candidate, previous):
    """Across snapshots exact F1/FP ties retain the earliest completed validation."""
    return previous is None or (exact_f1(candidate), -candidate['FP']) > (
        exact_f1(previous), -previous['FP'])
