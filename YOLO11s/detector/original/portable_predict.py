"""Explicit-path, sealed same-environment FP32 image inference for the archive."""
import argparse
import os
from pathlib import Path
from common import load_pt, read, sha, policy, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--detector', type=Path, required=True)
    p.add_argument('--module', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    runtime = a.output.resolve().parent/'runtime_settings'
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(runtime)
    device = policy()
    from native_adapter import NativeEngine, decode
    from context_or.model import ContextResidualHead
    from context_or.pipeline import score_part
    bundle = load_pt(a.module)
    assert bundle['status'] == 'SEALED' and bundle['completed_epochs'] == 100
    assert sha(a.detector) == bundle['frozen_m0']['checkpoint_sha256']
    engine = NativeEngine(a.detector)
    assert engine.identity() == bundle['feature_identity'], 'Exact backend/source identity required for certified replay'
    model = ContextResidualHead(512,128,.2).to(device)
    model.load_state_dict(bundle['model'])
    model.eval().requires_grad_(False)
    try:
        record, pooled = engine.predict(decode(a.image), a.image.name)
        base, score, gate = score_part(model,{k:v.unsqueeze(0) for k,v in pooled.items()},device)
        assert float(base[0]).hex() == record['native_m0_score_hex']
        m0 = bool(gate[0]) and base[0] >= bundle['frozen_m0']['threshold']
        m1 = bool(gate[0]) and score[0] >= bundle['m1_threshold']
        write(a.output, {'image_sha256':sha(a.image),'native':record,'m1_score':float(score[0]),'m1_score_hex':float(score[0]).hex(),
              'M0':int(m0),'M1':int(m1),'R1':int(m0 or m1),'detector_sha256':sha(a.detector),'module_sha256':sha(a.module),
              'm0_threshold_hex':bundle['frozen_m0']['threshold_hex'],'m1_threshold_hex':bundle['m1_threshold_hex']})
    finally:
        engine.close()


if __name__=='__main__':
    main()
