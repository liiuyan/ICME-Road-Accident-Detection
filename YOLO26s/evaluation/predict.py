import torch
from adapters.features import stream
from cvpr_exp.training import load
from y26_heads import make_head
from y26_fit import forward_scores, prepare_row
from y26_native import head_backend
from layout import ROOT, read, write, sha, csv_out, paper_order
from evaluation.report import summarize
from evaluation.replay import compare_to_paper, fit_validation, released_g3


def evaluate(seed, cfg, job, data, options, device, archived, dest, split="final_test"):
    selected = options
    if archived:
        # Check both the frozen detector and Ours against the matching references.
        options = dict(options)
        options["ours"] = {"head": "ours", "decision": "joint"}
    heads = {}
    resources = []
    weights = {}
    for head in dict.fromkeys(o["head"] for o in options.values()):
        if archived:
            p = ROOT / f"checkpoints/heads/seed{seed}" / (head+".pt")
            meta = read(p.with_suffix(".json"))
            if meta["detector_sha256"] != cfg["checkpoint_sha256"]:
                raise ValueError(f"Archived head belongs to another detector: {p}")
        else:
            folder = job / "runs" / f"d{seed}" / head
            p = folder / "selected.pt"
            meta = read(folder / "selection.json")
            cost = read(folder / "resources.json")
            resources.append({"seed":seed, "head":head, **{k:cost[k] for k in ("total","trainable","train_seconds")}})
        if sha(p) != meta["selected_sha256"]:
            raise ValueError(f"Selected weight changed: {p}")
        weights[head] = meta["selected_sha256"]
        sealed = load(p)
        if sealed["head_seed"] != seed or sealed["best"]["threshold_hex"] != meta["threshold_hex"]:
            raise ValueError(f"Wrong seed or threshold: {p}")
        model = make_head("ungated" if head == "ours" else head, seed).to(device).eval().requires_grad_(False)
        model.load_state_dict(sealed["best"]["model"],strict=True)
        heads[head] = model, float.fromhex(meta["threshold_hex"])
    predictions = {name:[] for name in ["baseline",*options]}
    for row, grid in stream(seed,cfg,data,split,device):
        base = bool(row["m0_prediction"])
        common = dict(image_id=row["image_id"], image_sha256=row["image_sha256"], label=row["label"],
                      q=row["q"], base=base, s0=float(row["s0"]), tau0_hex=cfg["threshold_hex"])
        predictions["baseline"].append(dict(**common, prediction=base))
        scores = {}
        with torch.no_grad(), head_backend():
            for head,(model,tau) in heads.items():
                # Use the same input mapping for fitting and scoring all three pooled heads.
                method = "ungated" if head == "ours" else head
                x = prepare_row(method, dict(row, F=grid))
                _, prob, eligible = forward_scores(method, model, [x], device)
                scores[head] = float(prob[0]), bool(eligible[0])
        for name,option in options.items():
            head = option["head"]
            score,ok = scores[head]
            tau = heads[head][1]
            branch = ok and score >= tau
            prediction = (base or branch) if option["decision"]=="joint" else branch
            predictions[name].append(dict(**common,eligible=ok,score=score,tau1_hex=tau.hex(),branch=branch,prediction=prediction))
    # Rectangular minibatches use aspect-ratio order. The paper tables use the split manifest order.
    for rows in predictions.values():
        paper_order(rows, split)
    if archived:
        released_g3(seed, split, cfg, predictions, weights["ours"], dest)
        if "ours" not in selected:
            del predictions["ours"]
    if split == "val":
        fit_validation(seed, job, selected, predictions, weights, archived, dest)
        return
    compare_to_paper(seed, predictions, selected, dest)
    measures = []
    fixed = None
    for name,rows in predictions.items():
        if len(rows)!=1567 or sum(r["label"] for r in rows)!=600:
            raise ValueError("Incomplete final test set")
        csv_out(dest/"predictions"/(name+".csv"),rows)
        row,budget = summarize(rows,name,seed,cfg["threshold_hex"])
        measures.append(row)
        if budget is not None:
            fixed = budget
    write(dest/"result.json", {"metrics":measures,"fixed_fp":fixed,"resources":resources})
