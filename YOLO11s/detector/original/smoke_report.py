"""Render real engineering Val smoke PR for plotting QA, never held-out evaluation."""
import argparse
from pathlib import Path
from common import ROOT, load_pt, policy, write, csv_write, sha
from context_or.model import ContextResidualHead
from context_or.pipeline import score_part
from evaluate import route_metrics
from plots import plots, context_curve

p=argparse.ArgumentParser()
p.add_argument('--run',type=Path,required=True)
a=p.parse_args()
run=a.run.resolve()
device=policy()
cache=load_pt(run/'train_val_cache_final.pt')
state=load_pt(run/'context_continuous_final/last_state.pt')
part=cache['splits']['val']
model=ContextResidualHead(512,128,.2).to(device)
model.load_state_dict(state['best']['model'])
bases,scores,gates=score_part(model,part,device)
items=[]
for row,base,score,gate in zip(part['rows'],bases,scores,gates):
    m0=int(gate and base>=cache['frozen_m0']['threshold'])
    m1=int(gate and score>=state['best']['threshold'])
    items.append({'image_id':row['id'],'scene':row['scene'],'label':row['label'],'native_m0_score':float(base),
                  'm1_score':float(score),'M0':m0,'M1':m1,'R1':max(m0,m1)})
output=run/'engineering_evaluation'
write(output/'SCOPE.json',{'scope':'ENGINEERING_SMOKE_ONLY','detector_epochs':2,'context_epochs':3,'split':'val'})
for group in ('overall','normal','complex'):
    selected=items if group=='overall' else [r for r in items if r['scene']==group]
    results=[]
    for route in ('M0','M1','R1'):
        metric,pr=route_metrics(selected,route)
        metric.update(seed=0,split='val (smoke)',group=group,scope='ENGINEERING_ONLY')
        results.append(metric)
        if pr:
            csv_write(output/'val'/group/(route+'_pr.csv'),pr)
    write(output/'val'/group/'metrics.json',results)
figures=plots(output)
assert len(figures)==6
context_curve(run/'context_continuous_final')
write(ROOT/'verification/PLOT_SMOKE_GATE.json',{'status':'RENDERED_AWAITING_VISUAL_QA','scope':'ENGINEERING_ONLY',
      'figures':figures,'plot_provenance_sha256':sha(output/'PLOT_PROVENANCE.json'),
      'raster_policy':'PNG600 plus SVG/PDF requested archival formats; TIFF not required for this delivery'})
