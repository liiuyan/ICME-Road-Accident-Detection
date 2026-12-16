"""Fresh process, all-Val raw image replay against sealed cached predictions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from common import ROOT, read, write, sha, load_pt, policy, state_sha, now
from context_or.model import ContextResidualHead
from context_or.pipeline import score_part
from context_or.metrics import select_threshold, gated_prediction
from native_adapter import NativeEngine, decode


def replay(run, cache, smoke_state=None):
    run, cache = run.resolve(), cache.resolve()
    device = policy()
    data = load_pt(cache)
    part = data['splits']['val']
    frozen = read(run/'m0_selection/FROZEN_M0.json')
    assert data['frozen_m0'] == frozen
    assert len(part['rows']) == 636
    if smoke_state:
        state = load_pt(smoke_state)
        assert state['cache_sha256'] == sha(cache)
        best = state['best']
        weights, threshold, expected_hex = best['model'], best['threshold'], [float(v).hex() for v in best['scores']]
        selected_epoch = best['epoch']
    else:
        bundle = load_pt(run/'context/bundle.pt')
        sealed = read(run/'context/FROZEN_M1.json')
        assert sha(run/'context/bundle.pt') == sealed['bundle_sha256']
        assert bundle['status'] == 'SEALED' and bundle['completed_epochs'] == 100
        assert bundle['cache_sha256'] == sha(cache) and bundle['feature_identity'] == data['feature_identity']
        assert bundle['frozen_m0'] == frozen
        weights, threshold, expected_hex = bundle['model'], bundle['m1_threshold'], bundle['selected_scores_hex']
        selected_epoch = bundle['selected_epoch']
    model = ContextResidualHead(512,128,.2).to(device)
    model.load_state_dict(weights)
    model.eval().requires_grad_(False)
    baseline_sha = state_sha(model.state_dict())
    bases, scores, gates = score_part(model,part,device)
    assert expected_hex == [float(v).hex() for v in scores]
    cutoff, metrics = select_threshold([r['label'] for r in part['rows']],scores,gates)
    assert cutoff.hex() == threshold.hex()
    engine = NativeEngine(ROOT/frozen['checkpoint'],hook=True)
    # Whole source identity must match; no tolerance or automatic cache relabeling.
    assert engine.identity() == data['feature_identity'], 'Feature/cache identity changed: regenerate engineering cache or investigate formal change'
    records=[]
    try:
        for i,(row,reference) in enumerate(zip(part['rows'],part['records'])):
            native, pooled = engine.predict(decode(ROOT/'data'/row['relative_path']),row['id'])
            assert native == reference, row['id']
            for key in ('context','confidence','mask'):
                assert torch.equal(pooled[key],part[key][i]), (row['id'],key)
            one={key:pooled[key].unsqueeze(0) for key in ('context','confidence','mask')}
            live_base,live_score,live_gate = score_part(model,one,device)
            assert float(live_base[0]).hex() == float(bases[i]).hex() == native['native_m0_score_hex']
            assert float(live_score[0]).hex() == float(scores[i]).hex()
            assert bool(live_gate[0]) == bool(gates[i]) == native['has_native_candidate']
            m0 = bool(gates[i]) and bases[i] >= frozen['threshold']
            m1 = bool(gated_prediction(live_score,live_gate,threshold)[0])
            assert m1 == (bool(gates[i]) and scores[i] >= threshold)
            records.append({'image_id':row['id'],'native_m0_score_hex':native['native_m0_score_hex'],
                            'm1_score_hex':float(live_score[0]).hex(),'M0':int(m0),'M1':int(m1),'R1':int(m0 or m1)})
            if i % 100 == 0:
                print(f'REPLAY {i}/636',flush=True)
    finally:
        engine.close()
    assert state_sha(model.state_dict()) == baseline_sha
    assert sha(ROOT/frozen['checkpoint']) == frozen['checkpoint_sha256']
    result={'status':'PASS','time':now(),'n':636,'smoke':bool(smoke_state),'threshold':threshold,
            'threshold_hex':threshold.hex(),'selected_epoch':selected_epoch,'cache_sha256':sha(cache),
            'model_tensor_sha256':baseline_sha,'feature_identity':engine.identity(),'metrics':metrics,'rows':records}
    path=run/'verification'/('SMOKE_FULL_VAL_REPLAY.json' if smoke_state else 'FULL_VAL_REPLAY.json')
    write(path,result)
    print('FULL_VAL_REPLAY_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--smoke-state',type=Path)
    a=p.parse_args()
    replay(a.run,a.cache,a.smoke_state)
