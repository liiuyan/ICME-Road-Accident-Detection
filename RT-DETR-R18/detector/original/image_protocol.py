"""Image-level selection is independent of the official COCO training control."""
import csv,hashlib,json,math,os
from fractions import Fraction
from pathlib import Path

FLOOR=0.001
SOURCE='29320b6fd828f8e0987a71426cf2d961b09dfed7'
RULES='2026-09-18-v4'

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()

def write_json(path,value):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+'.tmp'); temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); os.replace(temp,path)

def counts(rows,threshold):
 c={k:0 for k in ['TP','TN','FP','FN']}
 for r in rows:
  y=bool(r['y_true']); pred=r['image_score']>=threshold
  c['TP' if y and pred else 'FN' if y else 'FP' if pred else 'TN']+=1
 tp,tn,fp,fn=[c[k] for k in ['TP','TN','FP','FN']]
 return dict(c,n=len(rows),positive=tp+fn,negative=tn+fp,Precision=tp/(tp+fp) if tp+fp else 0.,Recall=tp/(tp+fn) if tp+fn else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)

def rank(c):
 den=2*c['TP']+c['FP']+c['FN']
 return (Fraction(2*c['TP'],den) if den else Fraction(0),-c['FP'])

def select_threshold(rows):
 scores=[r['image_score'] for r in rows]
 assert rows and all(math.isfinite(v) and 0<=v<=1 and (v==0 or v>=FLOOR) for v in scores)
 candidates=sorted({FLOOR,*[s for s in scores if s>0],math.nextafter(max(FLOOR,max(scores)),math.inf)})
 best=None
 for threshold in candidates:
  c=counts(rows,threshold)
  if best is None or (rank(c),threshold)>(rank(best),best['threshold']): best=dict(c,threshold=threshold,threshold_hex=threshold.hex(),threshold_dtype='float64',candidate_count=len(candidates))
 return best

def prediction_rows(manifest,predictions):
 expected={int(r['image_id']):r for r in manifest}
 assert set(predictions)==set(expected),(len(predictions),len(expected))
 rows=[]; boxes=[]
 for image_id,meta in expected.items():
  p=predictions[image_id]; scores=p['scores']; labels=p['labels']; coords=p['boxes']
  assert len(scores)==300 and len(scores)==len(labels)==len(coords)
  assert all(math.isfinite(s) and 0<=s<=1 for s in scores)
  assert all(l==0 for l in labels)
  keep=[i for i,s in enumerate(scores) if s>=FLOOR and labels[i]==0]
  rows.append(dict(meta,image_score=max([scores[i] for i in keep],default=0.),candidate_count=len(keep)))
  boxes.append({'image_id':image_id,'relative_path':meta['output_image'],'labels':labels,'scores':scores,'boxes_xyxy':coords})
 return rows,boxes

class PredictionCollector:
 """Callback copies already computed official outputs; it never invokes the model."""
 def __init__(self): self.predictions={}
 def __call__(self,results):
  for image_id,out in results.items():
   assert image_id not in self.predictions
   self.predictions[image_id]={k:v.detach().cpu().tolist() for k,v in out.items()}

def export_metrics(rows,threshold,out,metadata):
 """Frozen threshold only; AP/PR use every continuous image score, including zeros."""
 import sklearn
 from sklearn.metrics import average_precision_score,precision_recall_curve
 import matplotlib
 matplotlib.use('Agg')
 matplotlib.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','font.size':8,'axes.titlesize':9})
 import matplotlib.pyplot as plt
 out=Path(out); out.mkdir(parents=True,exist_ok=True)
 enriched=[]
 for r in rows:
  pred=int(r['image_score']>=threshold); y=r['y_true']
  enriched.append(dict(r,threshold=threshold,prediction=pred,confusion='TP' if y and pred else 'FN' if y else 'FP' if pred else 'TN',**metadata))
 write_json(out/'predictions.json',enriched)
 with (out/'predictions.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(enriched[0])); w.writeheader(); w.writerows(enriched)
 subsets={'overall':rows}
 if all(r['environment'] in ['normal','complex'] for r in rows): subsets.update({k:[r for r in rows if r['environment']==k] for k in ['normal','complex']})
 summary=[]
 for name,subset in subsets.items():
  assert subset
  y=[r['y_true'] for r in subset]; s=[r['image_score'] for r in subset]
  c=counts(subset,threshold); ap=float(average_precision_score(y,s,pos_label=1)); p,r,t=precision_recall_curve(y,s,pos_label=1)
  with (out/f'pr_{name}.csv').open('w',newline='') as f:
   w=csv.writer(f); w.writerow(['recall','precision','threshold']); w.writerows((float(rr),float(pp),float(t[i]) if i<len(t) else '') for i,(rr,pp) in enumerate(zip(r,p)))
  fig,ax=plt.subplots(figsize=(3.5,2.85)); ax.step(r,p,where='post',color='#0072B2',linewidth=1.7,label=f'AP = {ap:.4f}')
  ax.scatter([c['Recall']],[c['Precision']],s=26,color='#D55E00',label='Frozen val threshold',zorder=3)
  ax.set(xlim=(0,1.01),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title=f"{rows[0]['split']} / {name}")
  ax.grid(alpha=.18); ax.legend(frameon=False); fig.tight_layout()
  for ext in ['png','pdf','svg']: fig.savefig(out/f'pr_{name}.{ext}',dpi=600)
  from PIL import Image
  with Image.open(out/f'pr_{name}.png') as preview: preview.convert('L').save(out/f'pr_{name}_grayscale.png',dpi=(600,600))
  plt.close(fig)
  summary.append(dict(dataset=rows[0]['dataset'],split=rows[0]['split'],subset=name,threshold=threshold,image_AP=ap,sklearn_version=sklearn.__version__,**c,**metadata))
 write_json(out/'metrics.json',summary)
 return summary
