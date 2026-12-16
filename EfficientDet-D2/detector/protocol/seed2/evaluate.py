"""Reload frozen EMA, reproduce val, then evaluate both tests without threshold search."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve
import baseline as b
from protocol_metrics import *

def group_report(rows,threshold,group,path):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 y=np.array([r['y_true'] for r in rows]);s=np.array([r['score'] for r in rows],dtype=np.float64)
 assert len(y)>0 and np.isfinite(s).all()
 atomic_json(path/f'{group}_profile.json',{'n':len(y),'positive':int(y.sum()),'negative':int((1-y).sum()),'missing_scores':0,'zero_scores':int((s==0).sum()),'unique_scores':len(np.unique(s)),'score_min':float(s.min()),'score_max':float(s.max()),'score_quantiles':np.quantile(s,[0,.25,.5,.75,1]).tolist()})
 m=counts(y,s,threshold);m.update(group=group,image_AP=float(average_precision_score(y,s,pos_label=1)),sklearn_version=sklearn.__version__)
 precision,recall,ts=precision_recall_curve(y,s,pos_label=1,drop_intermediate=False)
 pts=[{'Recall':float(r),'Precision':float(p),'threshold':float(ts[i]) if i<len(ts) else ''} for i,(p,r) in enumerate(zip(precision,recall))]
 save_csv(path/f'{group}_PR.csv',pts)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','axes.linewidth':.7})
 # Reserve a separate legend area so low-AP curves remain fully visible.
 fig,ax=plt.subplots(figsize=(3.5,3.3));fig.subplots_adjust(left=.16,right=.96,bottom=.32,top=.87)
 ax.step(recall,precision,where='post',color='#0072B2',lw=1.3,label=f"AP = {m['image_AP']:.4f}")
 ax.axhline(float(y.mean()),color='#777777',ls='--',lw=.8,label='Positive prevalence')
 # A frozen operating point can lie exactly on an axis boundary.
 ax.plot(m['Recall'],m['Precision'],'o',color='#D55E00',ms=4,clip_on=False,label='Frozen val threshold')
 ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title=f"{group.replace('_',' ')} (n={len(y)})")
 ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
 handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,fontsize=7,loc='lower left',bbox_to_anchor=(.15,.015),frameon=False)
 fig.savefig(path/f'{group}_PR.png',dpi=300);fig.savefig(path/f'{group}_PR.svg');plt.close(fig)
 m.update(pr_points=f'{group}_PR.csv',pr_figure=f'{group}_PR.png')
 return m

def evaluate(phase,batch,only_val=False,output_tag=''):
 out=b.RUN_ROOT/(output_tag or phase);best=json.loads((out/'image_selection/best.json').read_text());ckpath=Path(best['checkpoint']);assert sha256(ckpath)==best['checkpoint_sha256']
 if phase=='formal':assert json.loads((out/'training_complete.json').read_text())['formal_complete']
 destination=out/('reload_verification' if only_val else 'evaluation');destination.mkdir(exist_ok=True)
 b.utils.random_seed(b.SEED,0);train_batch=json.loads((out/'actual_config.json').read_text())['args']['batch_size'];args=b.get_args(train_batch);model=b.new_model(False);ck=torch.load(ckpath,map_location='cpu');model.load_state_dict(ck['bench_state_dict_ema'],strict=True);model.eval();threshold=best['threshold'];assert float.fromhex(best['threshold_hex'])==threshold
 id_fields={'model':'tf_efficientdet_d2','seed':b.SEED,'checkpoint_sha256':best['checkpoint_sha256'],'source_commit':best['source_commit'],'protocol_sha256':best['protocol_sha256']}
 atomic_json(destination/'figure_contract.json',{'purpose':'Describe continuous image-score precision/recall of the frozen EMA; no test threshold selection','evidence':'Each original image exactly once, zeros retained, positive=accident','layout':'Separate 3.5 x 3.3 inch PR plots, Recall horizontal and Precision vertical; legend below the axes','backend':'matplotlib','export':'300 dpi PNG + editable-text SVG + full precision CSV points','statistics':'sklearn non-interpolated average_precision_score; a single seed, no fabricated intervals','operating_point':'Same complete-val frozen threshold for all groups'})
 summaries=[]
 for split in (['val'] if only_val else ['val','test','final_test']):
  ds=b.dataset(split);e=b.ImageEvaluator(ds)
  if split!='final_test':
   lv=b.loader(ds,args,model.config,batch=batch);bm=b.stable_validate(model,lv,args,e,log_suffix=f' (frozen EMA {split})')
  else:
   # Reuse the exact saved EMA bench, including anchor buffers. Empty labels are only
   # bookkeeping for its forward signature; final-test loss/box AP are not reported.
   lv=b.loader(ds,args,model.config,batch=batch,label=True)
   with torch.no_grad(),b.stable_inference():
    for i,(x,target) in enumerate(lv):
     det=model(x,target)['detections'];e.add_predictions(det,target)
     if i%10==0:print(f'FINAL_TEST batch={i}/{len(lv)}',flush=True)
   # Capture rows without inventing a final-test box metric.
   indices=e.img_indices;predictions=e.predictions;assert len(indices)==1567 and len(set(map(int,indices)))==1567
   rows=[];boxes=[]
   for idx,dets in zip(indices,predictions):
    rec=ds.records[int(idx)];assert np.isfinite(dets).all();kept=dets[(dets[:,4]>=SCORE_FLOOR)&(dets[:,5]==1)]
    rows.append({k:rec.get(k,'unknown') for k in ['dataset','split','image_id','output_image','y_true','environment','source','group_id','attributes','sha256']} | {'score':float(kept[:,4].max()) if len(kept) else 0.,'retained_boxes':len(kept)})
    boxes.append({'image_id':rec['image_id'],'boxes_xyxy_score_category1':kept.tolist()})
   e.rows=sorted(rows,key=lambda r:r['image_id']);e.boxes=boxes;bm={'map':None}
  if split=='val':
   saved=list(csv.DictReader((out/'image_selection'/f"val_predictions_v{best['validation_sequence']:04d}.csv").open()))
   assert [int(r['image_id']) for r in saved]==[r['image_id'] for r in e.rows]
   delta=np.abs(np.array([float(r['score']) for r in saved])-np.array([r['score'] for r in e.rows]))
   fixed=counts([r['y_true'] for r in e.rows],[r['score'] for r in e.rows],threshold)
   for k in ['TP','TN','FP','FN']:assert fixed[k]==best[k],(k,fixed,best)
   # No reselection is permitted: mismatch blocks all test inference.
   assert float(delta.max())<=1e-7,('val reloaded score mismatch',float(delta.max()))
   atomic_json(destination/'val_reload_check.json',{'n':len(saved),'maximum_score_difference':float(delta.max()),'counts_identical':True,'threshold_unchanged':True,'checkpoint_sha256':best['checkpoint_sha256'],'box_map':bm['map'],'selected_box_map':best['box_map']})
  per=classification_rows(e.rows,threshold,id_fields);save_csv(destination/f'{split}_predictions.csv',per);atomic_json(destination/f'{split}_boxes.json',e.boxes)
  groups=[('overall',e.rows)]+([(env,[r for r in e.rows if r['environment']==env]) for env in ['normal','complex']] if split!='final_test' else [])
  for name,rows in groups:
   m=group_report(rows,threshold,split+'_'+name,destination);m.update(dataset='final_test' if split=='final_test' else 'difficult_v2',split=split,subset=name,box_map_overall=bm['map'],**id_fields);summaries.append(m)
  b.atomic_json(destination/'progress.json',{'time':b.now(),'phase':'evaluation','last_completed_split':split,'run_id':b.IDENTITY['run_id']})
 atomic_json(destination/'metrics.json',summaries);save_csv(destination/'metrics.csv',summaries)
 atomic_json(destination/'evaluation_complete.json',{'time':b.now(),'run_id':b.IDENTITY['run_id'],'phase':phase,'only_val':only_val,'split_counts':{s:next(r['n'] for r in summaries if r['split']==s and r['subset']=='overall') for s in ['val'] if only_val} if only_val else {'val':636,'test':636,'final_test':1567},'test_threshold_search':False,'artifact_visual_review_pending':True})
 print(json.dumps(summaries,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','formal'],required=True);p.add_argument('--batch',type=int,default=32);p.add_argument('--only-val',action='store_true');p.add_argument('--output-tag',default='');a=p.parse_args();evaluate(a.phase,a.batch,a.only_val,a.output_tag)
