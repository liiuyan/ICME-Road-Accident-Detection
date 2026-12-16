"""Evaluate the native detector and score frozen heads in a separate numerical environment."""
import multiprocessing as mp
import os
from pathlib import Path
import traceback
from layout import ROOT, COUNTS, read, sha, write, csv_out
from evaluation.report import summarize
from paper_replay import check_released, compare_to_paper


def head_worker(pipe, seed, entries, device):
    try:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        from cvpr_exp import training
        from heads import JOINT, build, scores
        training.setup(seed, device)
        models = {}
        for head, (path, meta) in entries.items():
            if sha(path) != meta["selected_sha256"]:
                raise ValueError(f"Selected head hash differs: {path}")
            bundle = training.load(path)
            if (bundle["best"]["threshold_hex"] != meta["threshold_hex"]
                    or bundle.get("head_seed", bundle.get("seed")) != seed):
                raise ValueError(f"Head seed or threshold differs: {path}")
            model = build(head, seed).to(device).eval()
            model.load_state_dict(bundle["best"]["model"], strict=True)
            models[head] = model
        pipe.send((True, None))
        while True:
            batch = pipe.recv()
            if batch is None:
                break
            results = {}
            for head,model in models.items():
                if head in JOINT:
                    values = [scores(head,model,[row]) for row in batch]
                    results[head] = ([x[0][0] for x in values],[x[1][0] for x in values])
                else:
                    results[head] = scores(head,model,batch)
            pipe.send((True,results))
    except Exception:
        pipe.send((False,traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe):
    ok, result = pipe.recv()
    if not ok:
        raise RuntimeError(result)
    return result


def evaluate(seed,cfg,job,data,options,device,archived,dest,split="final_test"):
    selected = options
    if archived:
        # Validation has native references only. Final test also checks the classifier.
        options = {} if split == "val" else dict(options)
        options["ours"] = {"head": "ours", "decision": "joint"}
    from adapters.features import batches
    heads = list(dict.fromkeys(o["head"] for o in options.values()))
    entries, resources = {}, []
    for head in heads:
        if archived:
            path = ROOT/f"checkpoints/heads/seed{seed}"/(head+".pt")
            meta = read(path.with_suffix(".json"))
            if meta["detector_sha256"] != cfg["checkpoint_sha256"]:
                raise ValueError(f"Head belongs to another detector: {head}")
        else:
            folder = job/f"runs/d{seed}"/head
            path, meta = folder/"selected.pt", read(folder/"selection.json")
            info = read(folder/"resources.json")
            resources.append(dict(seed=seed,head=head,total=info["parameters"]["total"],
                                  trainable=info["parameters"]["trainable"],train_seconds=info["training_seconds"]))
        entries[head] = (str(path),meta)
    predictions = {key:[] for key in ["baseline",*options]}
    worker = None
    try:
        if heads:
            ctx = mp.get_context("spawn")
            pipe, child = ctx.Pipe()
            worker = ctx.Process(target=head_worker,args=(child,seed,entries,device))
            worker.start()
            child.close()
            receive(pipe)
        for batch in batches(seed,cfg,data,split,device):
            if heads:
                # Scores depend only on features and native detector outputs.
                pipe.send([{k:r[k] for k in ("q","s0","pooled","F","candidates")} for r in batch])
                scores = receive(pipe)
            for i,r in enumerate(batch):
                base = bool(r["m0_prediction"])
                common = dict(image_id=r["image_id"],image_sha256=r["image_sha256"],label=r["label"],
                              q=r["q"],base=base,s0=r["s0"],tau0_hex=cfg["threshold_hex"])
                predictions["baseline"].append(dict(**common,prediction=base))
                for key,opt in options.items():
                    head = opt["head"]
                    prob, gate = scores[head][0][i], scores[head][1][i]
                    tau = entries[head][1]["threshold_hex"]
                    branch = bool(gate) and prob >= float.fromhex(tau)
                    result = (base or branch) if opt["decision"] == "joint" else branch
                    predictions[key].append(dict(**common,eligible=bool(gate),score=prob,tau1_hex=tau,branch=branch,prediction=result))
            n = len(predictions["baseline"])
            if n%160 == 0: print(f"Seed {seed}: {n}/{COUNTS[split][0]}",flush=True)
    finally:
        if worker is not None:
            try:
                if worker.is_alive(): pipe.send(None)
            except (OSError,EOFError):
                pass
            pipe.close()
            worker.join(timeout=20)
            if worker.is_alive():
                worker.terminate()
                worker.join()
    if archived:
        check_released(ROOT, 'RT-DETR-R18', seed, split, cfg, predictions, dest)
        if split == "val":
            return
        if "ours" not in selected:
            del predictions["ours"]
    compare_to_paper(ROOT, 'RT-DETR-R18', seed, predictions, selected, dest)
    measures, fixed = [], None
    for name,rows in predictions.items():
        if len(rows)!=1567 or sum(r["label"] for r in rows)!=600:
            raise ValueError("Incomplete final test set")
        csv_out(dest/"predictions"/(name+".csv"),rows)
        record,budget = summarize(rows,name,seed,cfg["threshold_hex"])
        measures.append(record)
        if budget is not None: fixed = budget
    write(dest/"result.json",dict(metrics=measures,fixed_fp=fixed,resources=resources))
