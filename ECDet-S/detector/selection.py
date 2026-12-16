"""Select a native EMA on validation using the paper's threshold and tie rules."""
from pathlib import Path
import resource

import numpy as np
import torch
from engine.core import YAMLConfig
from engine.misc import dist_utils
from detector.frozen_metrics import select_threshold
from detector.state import state_sha
from layout import SHARED_DATA, csv_out, read, sha, write


@torch.inference_mode()
def infer(model, postprocessor, loader, rows, expected_ids):
    result = []
    for samples, targets in loader:
        samples = samples.to('cuda')
        outputs = model(samples)
        sizes = torch.stack([t['orig_size'] for t in targets]).to('cuda')
        predictions = postprocessor(outputs, sizes)
        for target, pred in zip(targets, predictions):
            image_id = int(target['image_id'])
            file_name = loader.dataset.coco.imgs[image_id]['file_name']
            row = rows[file_name]
            scores = pred['scores'][pred['labels']==0]
            assert torch.isfinite(scores).all()
            gate = bool(len(scores))
            score = float(scores.max().cpu()) if gate else 0.0
            assert 0.0 <= score <= 1.0
            result.append({'id':'difficult_v2/'+row['output_image'], 'coco_image_id':image_id,
                           'relative_path':row['output_image'], 'split':'val', 'environment':row['environment'],
                           'label':int(row['task_class']=='accident'), 'has_candidate':int(gate),
                           'candidate_count':len(scores), 'm0_score':score, 'm0_score_hex':score.hex()})
    assert len(result)==636 and sum(r['label'] for r in result)==212
    assert {r['id'] for r in result}==set(expected_ids)
    return result


def select_detector(seed, config, weights, out):
    # The 74-epoch configuration writes 14 periodic checkpoints before the stage switch.
    # "last" and "best" complete the same ordered set of 16 candidates as the paper.
    names = [f"checkpoint{n:04d}" for n in range(4, 70, 5)] + ["last", "best"]
    paths = [weights / (name + ".pth") for name in names]
    if not all(p.is_file() for p in paths):
        raise ValueError("The native candidate checkpoint set is incomplete")
    stamp = out / "selected.json"
    if stamp.is_file():
        selected = read(stamp)
        if selected["seed"] != seed or sha(weights / (selected["name"] + ".pth")) != selected["checkpoint_sha256"]:
            raise ValueError("Completed detector selection does not match the stored checkpoint")
        return selected

    current, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if current < limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    torch.set_num_threads(4)
    dist_utils.setup_seed(seed)
    cfg = YAMLConfig(str(config))
    model = cfg.model.to("cuda").eval().requires_grad_(False)
    post = cfg.postprocessor.to("cuda").eval()
    loader = cfg.val_dataloader
    assert loader.batch_size == 64 and len(loader.dataset) == 636 and not loader.drop_last
    samples = [r for r in read(SHARED_DATA / "DATA_MANIFEST.json")["rows"] if r["split"] == "val"]
    rows = {Path(r["relative_path"]).name: dict(output_image=str(Path(r["relative_path"]).relative_to("difficult_v2")),
            environment=r["scene"], task_class="accident" if r["label"] else "normal") for r in samples}
    ids = {r["id"] for r in samples}
    summaries = []
    for i, (name, path) in enumerate(zip(names, paths)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["ema"]["module"]
        epoch = checkpoint["last_epoch"]
        tensor_hash = state_sha(state)
        if name.startswith("checkpoint") and int(name[10:]) != epoch:
            raise ValueError(f"Checkpoint epoch differs from filename: {name}")
        model.load_state_dict(state, strict=True)
        del checkpoint, state
        predictions = infer(model, post, loader, rows, ids)
        assert state_sha(model.state_dict()) == tensor_hash
        y = np.asarray([r["label"] for r in predictions])
        scores = np.asarray([r["m0_score"] for r in predictions])
        gates = np.asarray([r["has_candidate"] for r in predictions], dtype=bool)
        threshold, metrics = select_threshold(y, scores, gates)
        for r in predictions:
            r["M0"] = int(r["has_candidate"] and r["m0_score"] >= threshold)
        csv_out(out / name / "predictions.csv", predictions)
        summaries.append(dict(seed=seed, name=name, epoch=epoch+1, tie_index=i,
                              checkpoint_sha256=sha(path), ema_tensor_sha256=tensor_hash,
                              threshold=float(threshold), threshold_hex=threshold.hex(), metrics=metrics))
    chosen = max(summaries, key=lambda r: (r["metrics"]["f1"], r["metrics"]["recall"],
                 r["metrics"]["precision"], -r["epoch"], -r["tie_index"]))
    checkpoint = torch.load(weights / (chosen["name"] + ".pth"), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["ema"]["module"], strict=True)
    del checkpoint
    replay = infer(model, post, loader, rows, ids)
    import csv
    with (out / chosen["name"] / "predictions.csv").open(newline="") as f:
        original = {r["id"]: r["m0_score_hex"] for r in csv.DictReader(f)}
    if state_sha(model.state_dict()) != chosen["ema_tensor_sha256"] or any(
            r["m0_score_hex"] != original[r["id"]] for r in replay):
        raise ValueError("The selected EMA did not reproduce its validation scores")
    write(out / "validation_candidates.json", summaries)
    write(stamp, chosen)
    return chosen
