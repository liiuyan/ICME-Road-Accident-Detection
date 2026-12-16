"""Per-image native candidate and pooled-feature identities for the published detectors."""
import gzip
import hashlib
import numpy as np
import torch
from y12_native import tree_hash
from layout import ROOT, read, sha


def release_reference(seed, split, detector):
    published = read(ROOT / f"checkpoints/detector/seed{seed}/selection.json")
    if detector["checkpoint_sha256"] != published["checkpoint_sha256"]:
        return None
    folder = ROOT / f"evaluation/reference/seed{seed}/native"
    index = folder / f"{split}.json"
    vectors = folder / f"{split}.f32.gz"
    manifest = read(ROOT / "environment/files.sha256.json")
    for path in (index, vectors):
        if sha(path) != manifest[str(path.relative_to(ROOT))]:
            raise ValueError(f"Damaged native reference: {path}")
    rows = read(index)
    with gzip.open(vectors, "rb") as f:
        values = np.frombuffer(f.read(), dtype="<f4").reshape(len(rows), 512).copy()
    return {r[0]: (r, value) for r, value in zip(rows, torch.from_numpy(values))}


def check_input(reference, row, native, grid):
    if reference is None:
        return
    expected, pooled = reference[row["image_id"]]
    boxes = native[:, :4].contiguous().numpy().tobytes()
    scores = native[:, 4].contiguous().numpy().tobytes()
    actual = [row["image_id"], row["image_sha256"], row["label"], row["q"], row["s0"].hex(),
              hashlib.sha256(boxes).hexdigest(), hashlib.sha256(scores).hexdigest(), tree_hash(grid)]
    if actual != expected or not bool((native[:, 5] == 0).all()):
        raise ValueError(f"Released detector candidate identity differs: {row['image_id']}")
    # The legacy pooled reference can be zero for empty proposals. It is only
    # a consistency check. Both routes consume the live full-image feature.
    if row["q"]:
        torch.testing.assert_close(row["pooled"], pooled, rtol=1e-5, atol=1e-6)

