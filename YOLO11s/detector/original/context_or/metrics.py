"""Thresholding and image-level OR. R1 intentionally has no continuous AP score."""
import numpy as np


def binary_metrics(labels, prediction):
    y, p = np.asarray(labels), np.asarray(prediction)
    if y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("Aligned, nonempty binary vectors required")
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = len(y) - tp - fp - fn
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    # Keep source arithmetic: a one-ULP difference can alter a selection tie.
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall,
                f1=2.0 * precision * recall / max(1e-12, precision + recall))


def gated_prediction(scores, gates, threshold):
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(gates, dtype=bool)
    if s.ndim != 1 or g.shape != s.shape or not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError("Invalid scores/gates")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Frozen threshold must be in [0,1]")
    return g & (s >= float(threshold))


def select_threshold(labels, scores, gates):
    """O(N log N); same candidates and F1/recall/precision/lower-cutoff tie rule."""
    y = np.asarray(labels, dtype=np.int64)
    s, g = np.asarray(scores, dtype=np.float64), np.asarray(gates, dtype=bool)
    binary_metrics(y, np.zeros_like(y))
    gated_prediction(s, g, 1.0)
    if s.shape != y.shape:
        raise ValueError("Labels and scores are not aligned")
    cutoffs = np.unique(np.r_[np.nextafter(0.0, 1.0), s[g], 1.0])
    order = np.argsort(s[g])
    ss, yy = s[g][order], y[g][order]
    sums = np.r_[0, np.cumsum(yy)]
    starts = np.searchsorted(ss, cutoffs, side="left")
    tp = sums[-1] - sums[starts]
    fp = len(ss) - starts - tp
    fn = y.sum() - tp
    recall = tp / max(int(y.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    f1 = 2.0 * precision * recall / np.maximum(1e-12, precision + recall)
    best = max(range(len(cutoffs)), key=lambda i: (f1[i], recall[i], precision[i], -cutoffs[i]))
    threshold = float(cutoffs[best])
    return threshold, binary_metrics(y, gated_prediction(s, g, threshold))


def decide(m0_scores, m1_scores, gates, m0_threshold, m1_threshold):
    m0 = gated_prediction(m0_scores, gates, m0_threshold)
    m1 = gated_prediction(m1_scores, gates, m1_threshold)
    return m0, m1, np.logical_or(m0, m1)


def compare(labels, m0, m1, r1):
    y = np.asarray(labels)
    if not np.array_equal(r1, np.logical_or(m0, m1)):
        raise ValueError("R1 must be exact binary OR")
    out = {name: binary_metrics(y, p) for name, p in (("M0", m0), ("M1", m1), ("R1", r1))}
    out.update(recovered_positive=int(((y == 1) & ~m0 & r1).sum()),
               added_false_positive=int(((y == 0) & ~m0 & r1).sum()),
               lost_baseline_positive=int((m0 & ~r1).sum()),
               f1_delta_pp=100 * (out["R1"]["f1"] - out["M0"]["f1"]),
               ap=None, ap_status="not_defined_for_binary_OR",
               metric_units="F1/precision/recall are fractions; f1_delta_pp is percentage points")
    return out
