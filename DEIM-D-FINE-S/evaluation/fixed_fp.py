"""Post-hoc comparison at the joint prediction’s false-positive budget."""
from collections import defaultdict
def flag(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def fixed_fp(rows, seed):
    cap = sum(not int(r["label"]) and flag(r["pred_OR"]) for r in rows)
    complete_fn = sum(int(r["label"]) and not flag(r["pred_OR"]) for r in rows)
    tau = float.fromhex(rows[0]["tau0_hex"])
    fp = sum(not int(r["label"]) and flag(r["pred_M0"]) for r in rows)
    fn = sum(int(r["label"]) and not flag(r["pred_M0"]) for r in rows)
    assert fp <= cap
    options = defaultdict(list)
    for r in rows:
        s = float.fromhex(r["s0_hex"])
        if flag(r["q"]) and s < tau:
            options[s].append(int(r["label"]))
    best = (fn, fp, -tau)
    for s, group in sorted(options.items(), reverse=True):
        fn -= sum(group)
        fp += len(group) - sum(group)
        if fp > cap:
            break
        best = min(best, (fn, fp, -s))
    return dict(seed=seed, fp_limit=cap, min_fn=best[0], actual_fp=best[1],
                tau0_hex=(-best[2]).hex(), Ours_FN=complete_fn, gap=best[0]-complete_fn)
