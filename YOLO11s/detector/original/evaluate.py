"""Frozen per-image routes, tied-score AP/PR and independent output readback."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from common import ROOT, ASSETS, read, write, sha, load_pt, policy, csv_write, now
from context_or.model import ContextResidualHead
from context_or.pipeline import score_part
from context_or.metrics import binary_metrics, gated_prediction


def ap_pr(labels, scores):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    y,s=np.asarray(labels,dtype=np.int64),np.asarray(scores,dtype=np.float64)
    assert len(y) and y.shape==s.shape and np.isfinite(s).all()
    distinct=sorted(set(s.tolist()),reverse=True)
    positives=int(y.sum())
    tp=fp=0
    ap=0.0
    points=[]
    # Each tied score is added as a group. The implementation is independent of sklearn.
    for cutoff in distinct:
        members=y[s==cutoff]
        added=int(members.sum())
        tp+=added
        fp+=len(members)-added
        precision=tp/(tp+fp)
        recall=tp/positives if positives else 1.0
        if positives:
            ap+=(added/positives)*precision
        points.append({'threshold':cutoff,'precision':precision,'recall':recall})
    points=points[::-1]+[{'threshold':None,'precision':1.0,'recall':0.0}]
    ref_ap=float(average_precision_score(y,s))
    p,r,t=precision_recall_curve(y,s,drop_intermediate=False)
    assert abs(ap-ref_ap)<=1e-12
    assert np.array_equal(t,np.array([v['threshold'] for v in points[:-1]]))
    assert np.allclose(p,[v['precision'] for v in points],rtol=0,atol=1e-12)
    assert np.allclose(r,[v['recall'] for v in points],rtol=0,atol=1e-12)
    return ap,points


def route_metrics(items, route):
    labels=[r['label'] for r in items]
    result=binary_metrics(labels,[r[route] for r in items])
    result.update(positive=sum(labels),negative=len(labels)-sum(labels),route=route)
    if route=='R1':
        result.update(image_AP=None,AP_status='undefined_binary_or')
        return result,None
    ap,pr=ap_pr(labels,[r['native_m0_score' if route=='M0' else 'm1_score'] for r in items])
    result.update(image_AP=ap,AP_status='defined_continuous_score')
    return result,pr


def changes(items):
    result={}
    conditions={
        'recovered_positive':lambda r:r['label']==1 and not r['M0'] and r['R1'],
        'added_false_positive':lambda r:r['label']==0 and not r['M0'] and r['R1'],
        'lost_baseline_positive':lambda r:r['M0'] and not r['R1'],
    }
    for name,condition in conditions.items():
        ids=[r['image_id'] for r in items if condition(r)]
        result[name+'_ids']=ids
        result[name]=len(ids)
    assert not result['lost_baseline_positive_ids']
    return result


def read_predictions(path):
    contract=read(ASSETS/'OUTPUT_CONTRACT.json')['per_image']
    with path.open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream)
        assert reader.fieldnames==[c['name'] for c in contract['columns']]
        result=[]
        for raw in reader:
            row={}
            for column in contract['columns']:
                name,value=column['name'],raw[column['name']]
                if value=='':
                    assert column['nullable'],name
                    row[name]=None
                elif column['type']=='bool01':
                    assert value in ('0','1')
                    row[name]=int(value)
                elif column['type']=='int64':
                    row[name]=int(value)
                elif column['type']=='float64':
                    row[name]=float(value)
                    assert np.isfinite(row[name])
                else:
                    row[name]=value
            assert row['native_m0_score'].hex()==row['native_m0_score_hex']
            assert row['m1_score'].hex()==row['m1_score_hex']
            assert row['m0_threshold'].hex()==row['m0_threshold_hex']
            assert row['m1_threshold'].hex()==row['m1_threshold_hex']
            assert row['has_native_candidate']==row['has_context_candidate']
            assert row['native_m0_score']==row['m1_base_score']
            assert row['M0']==int(bool(row['has_native_candidate']) and row['native_m0_score']>=row['m0_threshold'])
            assert row['M1']==int(bool(row['has_context_candidate']) and row['m1_score']>=row['m1_threshold'])
            assert row['R1']==int(bool(row['M0']) or bool(row['M1']))
            result.append(row)
    assert len({(r['seed'],r['split'],r['image_id']) for r in result})==len(result)
    return result


def evaluate(run,cache):
    import sklearn
    run,cache=run.resolve(),cache.resolve()
    device=policy()
    assert read(run/'verification/FULL_VAL_REPLAY.json')['status']=='PASS'
    m0=read(run/'m0_selection/FROZEN_M0.json')
    sealed=read(run/'context/FROZEN_M1.json')
    assert sha(run/'context/bundle.pt')==sealed['bundle_sha256']
    bundle=load_pt(run/'context/bundle.pt')
    data=load_pt(cache)
    assert data['frozen_m0']==bundle['frozen_m0']==m0
    assert data['feature_identity']==bundle['feature_identity']
    model=ContextResidualHead(512,128,.2).to(device)
    model.load_state_dict(bundle['model'])
    model.eval().requires_grad_(False)
    contract=read(ASSETS/'OUTPUT_CONTRACT.json')
    output=run/'evaluation'
    summaries=[]
    for split,part in data['splits'].items():
        if split=='train':
            continue
        assert split in ('val','test','final_test')
        bases,scores,gates=score_part(model,part,device)
        m1=gated_prediction(scores,gates,bundle['m1_threshold'])
        result=[]
        boxes=[]
        for i,(row,record) in enumerate(zip(part['rows'],part['records'])):
            assert bases[i].item().hex()==record['native_m0_score_hex']
            p0=record['has_native_candidate'] and record['native_m0_score']>=m0['threshold']
            item=dict(image_id=row['id'],relative_path=row['relative_path'],image_sha256=row['sha256'],dataset=row['dataset'],
                      split=split,scene=row['scene'],event_id=row['event_id'],group_id=row['group_id'],label=row['label'],seed=m0['seed'],
                      has_native_candidate=int(record['has_native_candidate']),has_context_candidate=int(gates[i]),
                      native_m0_score=record['native_m0_score'],native_m0_score_hex=record['native_m0_score_hex'],
                      m1_base_score=float(bases[i]),m1_score=float(scores[i]),m1_score_hex=float(scores[i]).hex(),
                      M0=int(p0),M1=int(m1[i]),R1=int(p0 or m1[i]),m0_threshold=m0['threshold'],m0_threshold_hex=m0['threshold_hex'],
                      m1_threshold=bundle['m1_threshold'],m1_threshold_hex=bundle['m1_threshold_hex'],
                      detector_epoch=m0['selected_epoch'],module_epoch=bundle['selected_epoch'],detector_sha256=m0['checkpoint_sha256'],
                      module_sha256=sealed['bundle_sha256'],run_id=run.name)
            result.append(item)
            boxes.append({**record,'image_sha256':row['sha256'],'relative_path':row['relative_path'],'seed':m0['seed'],'split':split})
        path=output/split/'predictions.csv'
        csv_write(path,result,[c['name'] for c in contract['per_image']['columns']])
        assert read_predictions(path)==result
        with (path.parent/'native_boxes.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
            for row in boxes:
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        for group in ('overall',) if split=='final_test' else ('overall','normal','complex'):
            items=result if group=='overall' else [r for r in result if r['scene']==group]
            group_root=output/split/group
            group_root.mkdir(parents=True,exist_ok=True)
            metrics=[]
            for route in ('M0','M1','R1'):
                metric,pr=route_metrics(items,route)
                metric.update(seed=m0['seed'],split=split,group=group,prediction_sha256=sha(path),prediction_path=str(path.relative_to(ROOT)))
                metrics.append(metric)
                if pr:
                    csv_write(group_root/(route+'_pr.csv'),pr)
            write(group_root/'metrics.json',metrics)
            write(group_root/'changes.json',{'seed':m0['seed'],'split':split,'group':group,'source_sha256':sha(path),**changes(items)})
            summaries.extend(metrics)
        write(output/split/'run.json',{'time':now(),'seed':m0['seed'],'run_id':run.name,'frozen_m0':m0,'frozen_m1':sealed,
              'feature_identity':data['feature_identity'],'cache_sha256':sha(cache),'predictions_sha256':sha(path),
              'native_boxes_sha256':sha(path.parent/'native_boxes.jsonl'),'sklearn_version':sklearn.__version__,
              'ap':'independent tied-score groups, cross-checked sklearn','full_val_replay_sha256':sha(run/'verification/FULL_VAL_REPLAY.json')})
    return summaries


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    evaluate(a.run,a.cache)
