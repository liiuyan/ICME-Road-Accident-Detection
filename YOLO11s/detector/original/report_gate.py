"""Clearly separated synthetic output-contract fixtures, never experimental results."""
import warnings
from pathlib import Path
import numpy as np
from common import ROOT, ASSETS, read, write, csv_write, sha, now
from evaluate import route_metrics, changes, ap_pr
from summary import build
from acceptance import verify_summary, verify_evaluation


def main():
    destination = ROOT/'verification/synthetic_output_contract'
    assert not destination.exists(), 'Keep each output-contract fixture immutable'
    destination.mkdir(parents=True)
    (destination/'README.md').write_text('SYNTHETIC FIXTURE ONLY. These are invented boundary inputs for software validation, not trained model results.\n', encoding='utf-8')
    contract = read(ASSETS/'OUTPUT_CONTRACT.json')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        for labels in ([0,0,0],[1,1,1],[0,1,0],[1,0,1]):
            for scores in ([0.,0.,0.],[1.,1.,1.],[.5,.5,.1],[0.,1.,.5]):
                ap_pr(labels,scores)
    for seed in (0,1,2):
        for split in ('val','test','final_test'):
            items = []
            for index in range(12):
                label = int(index % 3 == 0)
                base = float(np.float32([0., .2, .4, .6, .8, 1.][index % 6]))
                score = float(np.float32(min(1., max(0., base + (seed-1)*.2 + (0.3 if label else -.1))))) if base else 0.0
                threshold0 = float(np.nextafter(1., np.inf)) if seed == 1 else .5
                threshold1 = .3 + seed*.1
                gate = int(base > 0)
                m0,m1 = int(gate and base >= threshold0),int(gate and score >= threshold1)
                identifier = f'SYNTHETIC_FIXTURE_ONLY/seed{seed}/{split}/{index:03d}.jpg'
                items.append(dict(image_id=identifier,relative_path=identifier,image_sha256='0'*64,
                    dataset='final_test' if split=='final_test' else 'difficult_v2',split=split,
                    scene=None if split=='final_test' else ('normal' if index<6 else 'complex'),
                    event_id=None,group_id=None,label=label,seed=seed,has_native_candidate=gate,has_context_candidate=gate,
                    native_m0_score=base,native_m0_score_hex=base.hex(),m1_base_score=base,m1_score=score,m1_score_hex=score.hex(),
                    M0=m0,M1=m1,R1=max(m0,m1),m0_threshold=threshold0,m0_threshold_hex=threshold0.hex(),
                    m1_threshold=threshold1,m1_threshold_hex=threshold1.hex(),detector_epoch=2,module_epoch=3,
                    detector_sha256='1'*64,module_sha256='2'*64,run_id=f'SYNTHETIC_seed{seed}'))
            folder = destination/f'seed{seed}/evaluation'/split
            path = folder/'predictions.csv'
            csv_write(path,items,[c['name'] for c in contract['per_image']['columns']])
            for _,group in [g for g in contract['groups'] if g[0]==split]:
                selected = items if group=='overall' else [r for r in items if r['scene']==group]
                metrics = []
                for route in ('M0','M1','R1'):
                    metric,pr = route_metrics(selected,route)
                    metric.update(seed=seed,split=split,group=group,prediction_sha256=sha(path),prediction_path=str(path.relative_to(ROOT)))
                    metrics.append(metric)
                    if pr:
                        csv_write(folder/group/(route+'_pr.csv'),pr)
                write(folder/group/'metrics.json',metrics)
                write(folder/group/'changes.json',{'seed':seed,'split':split,'group':group,'source_sha256':sha(path),**changes(selected)})
        verify_evaluation(destination/f'seed{seed}/evaluation',seed,fixture=True)
    build(destination)
    result = verify_summary(destination,fixture=True)
    result.update(time=now(),case='synthetic_only_never_formal',AP_boundary_cases=16)
    write(ROOT/'verification/REPORT_CONTRACT_GATE.json',result)
    print(result)


if __name__=='__main__':
    main()
