"""Protocol runner. Reuse pinned EfficientDet training loop, transforms, losses and timm controls.
Additional image selection never drives optimization, EMA or the official AP saver.
"""
import argparse, copy, csv, datetime, hashlib, json, logging, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'efficientdet-pytorch'))
import train as official
import timm
from timm import utils
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from effdet import create_model, unwrap_bench
from effdet.data.dataset import DetectionDatset
from effdet.data.parsers.parser_coco import CocoParser
from effdet.data.parsers.parser_config import CocoParserCfg
from effdet.data.loader import create_loader
from effdet.data import resolve_input_config
from effdet.anchors import Anchors, AnchorLabeler
from effdet.evaluator import CocoEvaluator
from effdet.bench import DetBenchPredict
from omegaconf import OmegaConf
from protocol_metrics import *

RUN_ROOT=HERE.parent
IDENTITY=json.loads((RUN_ROOT/'identity/run.json').read_text())
# One run identity controls every random source and seed field.
SEED=int(IDENTITY['seed']);assert SEED in (0,1,2)
POSTPROCESS.update(image_branch_cudnn_benchmark=False,image_branch_cudnn_deterministic=True,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
def stable_inference():
 # Fix image-score inference kernels across training and independent evaluation processes.
 # This temporary context never changes the original training or official AP validation.
 return torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=torch.backends.cudnn.allow_tf32)
def stable_validate(model,loader,args,evaluator,log_suffix=''):
 with stable_inference():return official.validate(model,loader,args,evaluator,log_suffix=log_suffix)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic_torch(path,state):
 path=Path(path);tmp=path.with_name(path.name+'.tmp');torch.save(state,tmp)
 with tmp.open('rb') as f:os.fsync(f.fileno())
 os.replace(tmp,path)
def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def tensor_hash(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def get_args(batch):
 assert batch in (16,32)
 scale=batch/32
 args=official.parser.parse_args([str(RUN_ROOT/'data'),'--model','tf_efficientdet_d2','--num-classes','1','--pretrained','--no-pretrained-backbone','--native-amp','--model-ema','--batch-size',str(batch),'--lr',str(.004*scale),'--warmup-lr',str(.00005*scale),'--min-lr',str(.000005*scale),'--model-ema-decay',str(1-(1-.9983)*scale),'--epochs','150','--cooldown-epochs','10','--warmup-epochs','3','--seed',str(SEED),'--workers','4','--log-interval','10'])
 args.pretrained_backbone=False;args.prefetcher=True;args.distributed=False;args.device='cuda:0';args.world_size=1;args.rank=0;args.local_rank=0
 return args
def dataset(split):
 root=RUN_ROOT/'data'/('最终测试集' if split=='final_test' else 'difficult_v2')
 ds=DetectionDatset(root,parser=CocoParser(CocoParserCfg(ann_filename=RUN_ROOT/'data'/f'{split}.json')))
 records=json.loads((RUN_ROOT/'data'/f'{split}_manifest.json').read_text());assert len(ds)==len(records)
 assert ds.parser.img_ids==[r['image_id'] for r in records]
 ds.records=records
 # Parser must preserve every image and every original accident box.
 if split!='final_test':assert sum(len(ds.parser.get_ann_info(i)['cls']) for i in range(len(ds)))==sum(int(r['box_count']) for r in records)
 return ds
def loader(ds,args,config,training=False,batch=None,label=True):
 inp=resolve_input_config(args,model_config=config)
 labeler=AnchorLabeler(Anchors.from_config(config),1,match_threshold=.5) if label else None
 return create_loader(ds,input_size=inp['input_size'],batch_size=batch or args.batch_size,is_training=training,use_prefetcher=True,re_prob=0.,interpolation='random' if training else inp['interpolation'],fill_color=inp['fill_color'],mean=inp['mean'],std=inp['std'],num_workers=args.workers,distributed=False,pin_mem=False,anchor_labeler=labeler)

def new_model(pretrained):
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==IDENTITY['gpu_assignment']['uuid'],'Assigned GPU UUID must be set explicitly'
 os.environ['TORCH_HOME']=str(RUN_ROOT/'weights/torch')
 return create_model('tf_efficientdet_d2',bench_task='train',num_classes=1,pretrained=pretrained,pretrained_backbone=False,bench_labeler=False).cuda()

class ImageEvaluator(CocoEvaluator):
 """Capture the same FP32 EMA detections before COCO mutates/resets its buffers."""
 def __init__(self,ds):super().__init__(ds);self.ds=ds;self.rows=[];self.boxes=[];self.coco_stats=[]
 def evaluate(self,output_result_file=''):
  assert len(self.img_indices)==len(self.ds) and len(set(map(int,self.img_indices)))==len(self.ds)
  rows=[];boxes=[]
  for idx,dets in zip(self.img_indices,self.predictions):
   rec=dict(self.ds.records[int(idx)]);rec.setdefault('dataset','difficult_v2');assert np.isfinite(dets).all()
   kept=dets[(dets[:,4]>=SCORE_FLOOR)&(dets[:,5]==1)]
   score=float(kept[:,4].max()) if len(kept) else 0.
   rows.append({k:rec.get(k,'unknown') for k in ['dataset','split','image_id','output_image','y_true','environment','source','group_id','attributes','sha256']} | {'score':score,'retained_boxes':len(kept)})
   boxes.append({'image_id':rec['image_id'],'boxes_xyxy_score_category1':kept.tolist()})
  self.rows=sorted(rows,key=lambda r:r['image_id']);self.boxes=boxes
  # pycocotools loadRes([]) fails. Construct a valid empty detection set instead.
  from pycocotools.coco import COCO
  from pycocotools.cocoeval import COCOeval
  coco_preds,coco_ids=self._coco_predictions()
  if coco_preds:res=self.coco_api.loadRes(coco_preds)
  else:
   res=COCO();res.dataset={'images':copy.deepcopy(self.coco_api.dataset['images']),'categories':copy.deepcopy(self.coco_api.dataset['categories']),'annotations':[]};res.createIndex()
  ce=COCOeval(self.coco_api,res,'bbox');ce.params.imgIds=coco_ids;ce.evaluate();ce.accumulate();ce.summarize();self.coco_stats=ce.stats.tolist();metric=float(ce.stats[0]);self.reset();return metric

class AuditScaler(utils.NativeScaler):
 """Identical native AMP update order, with finite-loss and per-step gradient audit."""
 def __init__(self,out):super().__init__();self.out=out;self.step=0;self.epoch=0;self.observation={};self.skipped=0
 def __call__(self,loss,optimizer,clip_grad=None,clip_mode='norm',parameters=None,create_graph=False,need_update=True):
  if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at epoch={self.epoch} step={self.step}')
  self._scaler.scale(loss).backward(create_graph=create_graph)
  if need_update:
   params=list(parameters);assert params,'Gradient clipping parameter iterator exhausted'
   self._scaler.unscale_(optimizer)
   grads=[p.grad for p in params if p.grad is not None]
   norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach(),2) for g in grads]),2)
   grad_finite=bool(torch.isfinite(norm));scale_before=float(self._scaler.get_scale())
   utils.dispatch_clip_grad(params,clip_grad,mode=clip_mode)
   self._scaler.step(optimizer);self._scaler.update();scale_after=float(self._scaler.get_scale());skipped=scale_after<scale_before;self.skipped+=int(skipped)
   event={'time':now(),'epoch':self.epoch,'step':self.step,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm) if grad_finite else None,'gradient_finite':grad_finite,'amp_scale':scale_after,'optimizer_step_skipped':skipped,'total_skips':self.skipped,'lr':[g['lr'] for g in optimizer.param_groups],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),**self.observation}
   self.last_event=event
   append_json(self.out/'steps.jsonl',event)
   if self.step%10==0:atomic_json(self.out/'progress.json',dict(event,phase='train',run_id=IDENTITY['run_id']))
   self.step+=1

def selection(out,ema,evaluator,epoch,boxmap,phase):
 sel=out/'image_selection';sel.mkdir(exist_ok=True)
 history=sel/'history.jsonl';seq=sum(1 for _ in history.open())+1 if history.exists() else 1
 old=json.loads((sel/'best.json').read_text()) if (sel/'best.json').exists() else None
 candidate=select_threshold([r['y_true'] for r in evaluator.rows],[r['score'] for r in evaluator.rows])
 candidate.update({'run_id':IDENTITY['run_id'],'model':'tf_efficientdet_d2','seed':SEED,'epoch':epoch,'completed_epochs':epoch+1,'validation_sequence':seq,'stage':phase,'validation_count':len(evaluator.rows),'box_map':boxmap,'state':'state_dict_ema','source_commit':IDENTITY['source_commit'],'public_rules':IDENTITY['public_rules'],'protocol_sha256':IDENTITY['protocol_sha256'],'postprocess':POSTPROCESS,'time':now()})
 improved=is_better(candidate,old)
 if improved:
  # Immutable per-improvement name makes weight/record publication crash-safe.
  path=sel/f'best_ema_v{seq:04d}.pth'
  atomic_torch(path,{'state_dict_ema':{k:v.detach().cpu().clone() for k,v in unwrap_bench(ema).state_dict().items()},'bench_state_dict_ema':{k:v.detach().cpu().clone() for k,v in ema.module.state_dict().items()},'selection':candidate})
  candidate.update(checkpoint=str(path),checkpoint_sha256=sha256(path))
  save_csv(sel/f'val_predictions_v{seq:04d}.csv',evaluator.rows);atomic_json(sel/f'val_boxes_v{seq:04d}.json',evaluator.boxes)
  atomic_json(sel/'best.json',candidate)
  # Image snapshots are independent of native top-10 cleanup. Retain all improvements.
 append_json(history,dict(candidate,improved=improved));return candidate,improved

def save_resume(out,saver,scheduler,scaler,epoch):
 state=torch.load(out/'official/last.pth.tar',map_location='cpu')
 # EMA also averages floating anchor buffers in DetBenchTrain; preserve the full validation bench.
 state['bench_state_dict']={k:v.detach().cpu().clone() for k,v in saver.model.state_dict().items()}
 state['bench_state_dict_ema']={k:v.detach().cpu().clone() for k,v in saver.model_ema.module.state_dict().items()}
 state['task_state']={'run_id':IDENTITY['run_id'],'protocol_sha256':IDENTITY['protocol_sha256'],'scheduler':scheduler.state_dict(),'rng':rng_state(),'saver':{'checkpoint_files':saver.checkpoint_files,'best_epoch':saver.best_epoch,'best_metric':saver.best_metric},'audit_step':scaler.step,'amp_skips':scaler.skipped,'image_best':json.loads((out/'image_selection/best.json').read_text())}
 atomic_torch(out/'resume.pth',state)

def restore(path,model,ema,opt,scaler,scheduler,saver):
 ck=torch.load(path,map_location='cpu');extra=ck['task_state'];assert extra['run_id']==IDENTITY['run_id'] and extra['protocol_sha256']==IDENTITY['protocol_sha256']
 model.load_state_dict(ck['bench_state_dict'],strict=True);ema.module.load_state_dict(ck['bench_state_dict_ema'],strict=True);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['amp_scaler']);scheduler.load_state_dict(extra['scheduler'])
 for k,v in extra['saver'].items():setattr(saver,k,v)
 for p,_ in saver.checkpoint_files:assert Path(p).is_file()
 assert sha256(extra['image_best']['checkpoint'])==extra['image_best']['checkpoint_sha256']
 current=json.loads((Path(path).parent/'image_selection/best.json').read_text())
 # Never silently roll back image selection after an interrupted validation/save transaction.
 assert current==extra['image_best'],'Selection advanced beyond complete resume checkpoint; primary agent must diagnose'
 scaler.step=extra['audit_step'];scaler.skipped=extra['amp_skips'];restore_rng(extra['rng'])
 # Verify all restored values, including optimizer/scaler and RNG, before any new training.
 def exact(a,c):
  if isinstance(a,torch.Tensor):return torch.equal(a.detach().cpu(),c.detach().cpu())
  if isinstance(a,np.ndarray):return np.array_equal(a,c)
  if isinstance(a,dict):return a.keys()==c.keys() and all(exact(a[k],c[k]) for k in a)
  if isinstance(a,(tuple,list)):return len(a)==len(c) and all(exact(x,y) for x,y in zip(a,c))
  return a==c
 checks={'online_bench':exact(model.state_dict(),ck['bench_state_dict']),'ema_bench':exact(ema.module.state_dict(),ck['bench_state_dict_ema']),'optimizer':exact(opt.state_dict(),ck['optimizer']),'amp_scaler':exact(scaler.state_dict(),ck['amp_scaler']),'scheduler':exact(scheduler.state_dict(),extra['scheduler']),'rng':exact(rng_state(),extra['rng'])}
 assert all(checks.values()),checks
 append_json(Path(path).parent/'resume_restore_checks.jsonl',{'time':now(),'resume_checkpoint_sha256':sha256(path),'next_epoch':ck['epoch']+1,'checks':checks,'historical_image_best_preserved':True,'official_best_epoch':saver.best_epoch})
 return ck['epoch']+1

def run(args_cli):
 out=RUN_ROOT/(args_cli.output_tag or args_cli.phase);out.mkdir(exist_ok=True);(out/'official').mkdir(exist_ok=True)
 if not args_cli.resume and (out/'resume.pth').exists():raise RuntimeError('Refusing to overwrite an existing run')
 utils.setup_default_logging(log_path=str(out/('resume.log' if args_cli.resume else 'train.log')))
 args=get_args(args_cli.batch);utils.random_seed(SEED,0);torch.cuda.set_device(0)
 model=new_model(pretrained=not bool(args_cli.resume));opt=create_optimizer(args,model);scaler=AuditScaler(out);ema=utils.ModelEmaV2(model,decay=args.model_ema_decay);sched,total=create_scheduler(args,opt);assert total==160
 train_ds=dataset('train');val_ds=dataset('val');lt=loader(train_ds,args,model.config,True);lv=loader(val_ds,args,model.config,batch=args_cli.val_batch)
 assert len(lt)==math.ceil(2973/args.batch_size) and len(val_ds)==636
 saver=utils.CheckpointSaver(model,opt,args=args,model_ema=ema,amp_scaler=scaler,checkpoint_dir=str(out/'official'),max_history=10,unwrap_fn=unwrap_bench)
 evaluator=ImageEvaluator(val_ds)
 start=restore(args_cli.resume,model,ema,opt,scaler,sched,saver) if args_cli.resume else 0
 atomic_json(out/(f'actual_config_resume_epoch{start}.json' if args_cli.resume else 'actual_config.json'),{'args':vars(args),'val_batch':args_cli.val_batch or args.batch_size,'model_config':OmegaConf.to_container(model.config,resolve=True),'total_epochs':total,'batches_per_epoch':len(lt),'last_batch_size':2973%args.batch_size,'postprocess':POSTPROCESS,'identity':IDENTITY,'torch':torch.__version__,'torch_cuda':torch.version.cuda,'timm':timm.__version__,'gpu':torch.cuda.get_device_name(0),'cudnn_benchmark':torch.backends.cudnn.benchmark,'train_scope':'all parameters','scheduler_state':sched.state_dict(),'optimizer_groups':[{'lr':g['lr'],'weight_decay':g['weight_decay'],'momentum':g['momentum'],'nesterov':g['nesterov'],'parameter_count':sum(p.numel() for p in g['params'])} for g in opt.param_groups]})
 def observe(module,inputs,result):
  if module.training:
   scaler.observation={'batch_size':int(inputs[0].shape[0]),'positive_anchors':float(inputs[1]['label_num_positives'].sum()),'all_negative_anchors':bool((inputs[1]['label_num_positives']==0).all()),'class_loss':float(result['class_loss'].detach()),'box_loss':float(result['box_loss'].detach())}
 hook=model.register_forward_hook(observe)
 logging.info('Scheduled epochs: %d; phase=%s; run_id=%s',total,args_cli.phase,IDENTITY['run_id'])
 limit=total if args_cli.phase=='formal' else args_cli.stop_after
 for epoch in range(start,limit):
  t=time.time();scaler.epoch=epoch;torch.cuda.reset_peak_memory_stats()
  tm=official.train_epoch(epoch,model,lt,opt,args,lr_scheduler=sched,amp_autocast=torch.cuda.amp.autocast,loss_scaler=scaler,model_ema=ema)
  train_peak=torch.cuda.max_memory_allocated();torch.cuda.reset_peak_memory_stats()
  atomic_json(out/'progress.json',{'time':now(),'run_id':IDENTITY['run_id'],'phase':'validation','epoch':epoch,'step':scaler.step})
  vm=official.validate(ema.module,lv,args,evaluator,log_suffix=' (EMA FP32)');val_peak=torch.cuda.max_memory_allocated()
  assert math.isfinite(vm['loss']) and math.isfinite(vm['map'])
  # Additional image inference/selection is read-only, with RNG restored afterwards.
  saved_rng=rng_state();before=tensor_hash(ema) if args_cli.phase=='smoke' else None
  # Native benchmark-selected kernels were not reproducible across processes at an exact
  # threshold boundary. Keep official AP control untouched and run a separate read-only
  # deterministic FP32 image branch, restoring RNG before the next training epoch.
  image_evaluator=ImageEvaluator(val_ds)
  image_vm=stable_validate(ema.module,lv,args,image_evaluator,log_suffix=' (image EMA reproducible FP32)')
  row,improved=selection(out,ema,image_evaluator,epoch,vm['map'],'warmup' if epoch<3 else 'cosine' if epoch<150 else 'cooldown')
  if before is not None:assert before==tensor_hash(ema),'Image selection modified EMA parameters or BN'
  restore_rng(saved_rng)
  sched.step(epoch+1,vm['map']);saver.save_checkpoint(epoch,vm['map']);save_resume(out,saver,sched,scaler,epoch)
  summary={'time':now(),'epoch':epoch,'completed_epochs':epoch+1,'elapsed_seconds':time.time()-t,'train_loss':tm['loss'],'val_loss':vm['loss'],'box_map':vm['map'],'image_branch_box_map':image_vm['map'],'image_F1':row['F1'],'image_FP':row['FP'],'image_FN':row['FN'],'threshold':row['threshold'],'image_improved':improved,'train_peak_bytes':train_peak,'val_peak_bytes':val_peak,'amp_skips':scaler.skipped,'step':scaler.step}
  append_json(out/'epochs.jsonl',summary);atomic_json(out/'progress.json',dict(summary,phase='epoch_complete',run_id=IDENTITY['run_id']));logging.info('PROTOCOL_EPOCH %s',json.dumps(summary))
 hook.remove();atomic_json(out/'training_complete.json',{'time':now(),'run_id':IDENTITY['run_id'],'completed_epochs':limit,'required_epochs':total,'formal_complete':args_cli.phase=='formal' and limit==total,'evaluation_pending':True})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','formal'],required=True);p.add_argument('--batch',type=int,default=32);p.add_argument('--val-batch',type=int);p.add_argument('--stop-after',type=int,default=2);p.add_argument('--resume',default='');p.add_argument('--output-tag',default='');run(p.parse_args())
