"""Validate published detector outputs against the original paired module inputs."""
import gzip
import hashlib
import json
import torch
from d2_native import tree_hash
from layout import ROOT, SHARED_DATA, read, sha


def released(seed, cfg):
    selection = read(ROOT / f"checkpoints/detector/seed{seed}/selection.json")
    return cfg["checkpoint_sha256"] == selection["checkpoint_sha256"]


def input_bytes(seed, split):
    key = f"seed{seed}/{split}"
    path = SHARED_DATA / "efficientdet_d2/prepared" / (key + ".json.gz")
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != read(ROOT / "environment/prepared-inputs.json")[key]:
        raise ValueError(f"Published input checksum differs for {key}")
    return raw


def release_reference(seed, split, cfg):
    if not released(seed, cfg):
        return None
    original = json.loads(input_bytes(seed, split))
    if (original["identity"]["detector_sha256"] != cfg["checkpoint_sha256"]
            or original["m0_threshold_hex"] != cfg["threshold_hex"]):
        raise ValueError("Wrong published module input")
    index = ROOT / f"evaluation/reference/seed{seed}/native/{split}.json"
    inventory = read(ROOT / "environment/files.sha256.json")
    if sha(index) != inventory[str(index.relative_to(ROOT))]:
        raise ValueError("Native candidate and P3 reference checksum differs")
    rows = {}
    for row, expected in zip(original["rows"], read(index), strict=True):
        if row["image_id"] != expected[0]:
            raise ValueError("Wrong native prediction order")
        rows[expected[0]] = row, expected
    return rows


def check_input(reference, row, native, grid):
    if reference is None:
        return
    saved, expected = reference[row["image_id"]]
    if (row["image_sha256"], row["label"], row["q"], row["s0"]) != (
            saved["image_sha256"], saved["label"], saved["q"], saved["s0"]):
        raise ValueError(f"Released detector score or image differs: {row['image_id']}")
    boxes = hashlib.sha256(native[:, :4].contiguous().numpy().tobytes()).hexdigest()
    scores = hashlib.sha256(native[:, 4].contiguous().numpy().tobytes()).hexdigest()
    if [boxes, scores, tree_hash(grid)] != expected[1:] or not bool((native[:, 5] == 1).all()):
        raise ValueError(f"Native candidate or P3 grid differs: {row['image_id']}")
    # The legacy pooled reference can be zero for empty proposals. It is only
    # a consistency check. Both routes consume the live full-image feature.
    if row["q"]:
        torch.testing.assert_close(row["pooled"], torch.tensor(saved["pooled"]), rtol=1e-5, atol=1e-6)

