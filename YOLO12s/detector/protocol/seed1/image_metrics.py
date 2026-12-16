"""Protocol image decisions; exact rational F1 comparisons, never test tuning."""
import math
from fractions import Fraction


def counts(rows, threshold):
    assert threshold > 0
    result = dict(TP=0, TN=0, FP=0, FN=0)
    for row in rows:
        positive = row["score"] >= threshold
        result[("T" if positive == bool(row["y_true"]) else "F") + ("P" if positive else "N")] += 1
    tp, tn, fp, fn = (result[k] for k in ("TP", "TN", "FP", "FN"))
    result.update(n=len(rows), positives=tp + fn, negatives=tn + fp,
                  Precision=tp / (tp + fp) if tp + fp else 0.0,
                  Recall=tp / (tp + fn) if tp + fn else 0.0,
                  F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return result


def f1_ratio(result):
    denominator = 2 * result["TP"] + result["FP"] + result["FN"]
    return Fraction(2 * result["TP"], denominator) if denominator else Fraction(0)


def select_threshold(rows):
    scores = [r["score"] for r in rows]
    assert rows and all(math.isfinite(s) and 0 <= s <= 1 for s in scores)
    # Python binary64 defines nextafter and the persisted full precision threshold.
    thresholds = {0.001, math.nextafter(max(0.001, max(scores)), math.inf)}
    thresholds.update(s for s in scores if s > 0)
    candidates = [(counts(rows, t), t) for t in thresholds]
    metrics, threshold = max(candidates, key=lambda pair: (f1_ratio(pair[0]), -pair[0]["FP"], pair[1]))
    return {**metrics, "threshold": threshold, "threshold_hex": threshold.hex(), "candidate_count": len(thresholds)}


def improves(candidate, previous):
    # Equal F1 and FP retain the first completed validation, regardless of threshold.
    return previous is None or (f1_ratio(candidate), -candidate["FP"]) > (f1_ratio(previous), -previous["FP"])


def self_test():
    sample = [{"score": .7, "y_true": 1}, {"score": .2, "y_true": 0}, {"score": 0., "y_true": 0}]
    best = select_threshold(sample)
    assert best["threshold"] == .7 and best["F1"] == 1
    assert counts(sample, .7)["TP"] == 1  # inclusive comparison
    zero = select_threshold([{"score": 0., "y_true": 0}])
    assert zero["threshold"] == math.nextafter(.001, math.inf)
    assert not improves({**best, "threshold": .9}, best)
    all_zero_positive = select_threshold([{"score": 0., "y_true": 1}])
    assert all_zero_positive["FN"] == 1 and all_zero_positive["F1"] == 0
    print("image_metrics exact ties, no boxes, all-negative, inclusive threshold: PASS")


if __name__ == "__main__":
    self_test()
