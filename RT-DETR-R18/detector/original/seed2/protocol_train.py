"""Official RT-DETR training calls with auditable independent selection and recovery."""
import argparse,copy,datetime,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(os.environ['RTDETR_RUN_ROOT'])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'vendor'))
from src.core import YAMLConfig
from src.misc import dist
from src.data import get_coco_api_from_dataset
from src.solver.solver import BaseSolver
from src.solver.det_engine import train_one_epoch,evaluate
from image_protocol import *
from evaluation_backend import POLICY,backend_flags,evaluation_backend

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def rng_state(): return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def set_rng(r):
 random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch']); torch.cuda.set_rng_state_all(r['cuda'])
def atomic_torch(path,state):
 path=Path(path); tmp=path.with_name(path.name+'.tmp'); torch.save(state,tmp); os.replace(tmp,path)

def save_numbered_checkpoint(path,state,archive_dir=None):
 # Placement only: retain the same complete native state and visible filename on either task filesystem.
 path=Path(path)
 if archive_dir is None:
  atomic_torch(path,state); return
 destination=Path(archive_dir)/path.name; destination.parent.mkdir(parents=True,exist_ok=True)
 atomic_torch(destination,state)
 temporary=path.with_name(path.name+'.linktmp'); temporary.unlink(missing_ok=True)
 temporary.symlink_to(destination); os.replace(temporary,path)

def digest_state(module):
 import hashlib
 h=hashlib.sha256()
 for k,v in module.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

class ProtocolSolver(BaseSolver):
 def __init__(self,cfg,stage,seed):
  # The official factories consume nested transform dictionaries; retain their input before construction.
  self.resolved_config=copy.deepcopy(cfg.yaml_cfg)
  super().__init__(cfg); self.stage=stage; self.pending=None; self.best_stat={'epoch':-1}; self.selection=None; self.sequence=0; self.load_record=None
  self.storage_plan=None  # All numbered checkpoints stay in the allocated local output.
  if self.storage_plan: assert self.storage_plan['verified'] and self.storage_plan['run_id']==ROOT.name
  self.metadata={'model':'RT-DETR-R18','seed':seed,'source_commit':SOURCE,'public_rules':RULES,'protocol_sha256':'59c38b6a931b6cd0bcd2f03a4ae2ca7bffc542cc1ca3ffb4d7c5fb54d8c8fa4e','run_id':ROOT.name,'ema':True,'score_floor':FLOOR,'postprocess':'official top300, no NMS, accident class0','inference_precision':'FP32, autocast disabled','stage':stage}
  self.metadata['evaluation_backend']=POLICY.copy()
 def load_tuning_state(self,path):
  ck=torch.load(path,map_location='cpu'); state=ck['ema']['module'] if 'ema' in ck else ck['model']
  matched,infos=self._matched_state(self.model.state_dict(),state)
  self.load_record=dict(infos,matched_keys=len(matched),model_keys=len(self.model.state_dict()),checkpoint_sha256=sha256(path),source_branch='ema' if 'ema' in ck else 'model')
  allowed={'decoder.denoising_class_embed.weight','decoder.enc_score_head.weight','decoder.enc_score_head.bias',*[f'decoder.dec_score_head.{i}.{s}' for i in range(3) for s in ['weight','bias']]}
  # The official Paddle conversion omits PyTorch BN counters; native -t leaves these nonlearned buffers at zero.
  counters={name+'.num_batches_tracked' for name,module in self.model.named_modules() if isinstance(module,torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats}
  assert set(infos['missed']).issubset(counters) and set(infos['unmatched'])==allowed,self.load_record
  assert all(self.model.state_dict()[key].numel()==1 and self.model.state_dict()[key].item()==0 for key in infos['missed'])
  self.load_record['missing_bn_counters_keep_native_zero']=len(infos['missed'])
  self.model.load_state_dict(matched,strict=False)
  assert all(torch.equal(self.model.state_dict()[k].cpu(),v) for k,v in matched.items())
  assert all(self.model.state_dict()[key].item()==0 for key in infos['missed'])
  print('PRETRAIN_LOAD',json.dumps(self.load_record),flush=True)
 def state_dict(self,last_epoch):
  s=super().state_dict(last_epoch)
  # Complete RNG and selection state are additive; native optimizer/scheduler/EMA stay intact.
  s['protocol_state']={'metadata':self.metadata,'rng':rng_state(),'pending_validation':self.pending,'best_stat':self.best_stat,'selection':self.selection,'validation_sequence':self.sequence}
  return s
 def load_state_dict(self,state):
  super().load_state_dict(state); self.last_epoch=state['last_epoch']
  p=state['protocol_state']; assert p['metadata']['run_id']==ROOT.name and p['metadata']['stage']==self.stage
  assert p['metadata']['seed']==self.metadata['seed'], 'A different seed cannot be resumed into this run'
  assert p['metadata']['evaluation_backend']==POLICY, 'Resume must use the same approved evaluation backend'
  self.pending=p['pending_validation']; self.best_stat=p['best_stat']; self.selection=p['selection']; self.sequence=p['validation_sequence']; self.restore_rng=p['rng']
  # Never silently regress the independent history when recovering a checkpoint.
  disk_best=self.output_dir/'image_selection/best.json'
  records=sorted((self.output_dir/'image_selection/history').glob('*.json'))
  if records:
   last_record=json.loads(records[-1].read_text())
   allowed_sequence=self.sequence+(1 if self.pending is not None else 0)
   assert last_record['validation_sequence']<=allowed_sequence, 'Checkpoint is older than committed image-selection history; explicit recovery diagnosis required'
  if disk_best.exists():
   persisted=json.loads(disk_best.read_text())
   assert sha256(self.output_dir/persisted['checkpoint'])==persisted['checkpoint_sha256']
   if self.selection is None or rank(persisted)>rank(self.selection) or (rank(persisted)==rank(self.selection) and persisted['validation_sequence']<self.selection['validation_sequence']): self.selection=persisted
 def status(self,phase,epoch,**kw):
  write_json(self.output_dir/'status.json',dict(self.metadata,phase=phase,epoch=epoch,epoch_1based=epoch+1,timestamp=now(),pid=os.getpid(),ema_updates=self.ema.updates,**kw))
 def save_native(self,epoch):
  state=self.state_dict(epoch); atomic_torch(self.output_dir/'checkpoint.pth',state)
  if (epoch+1)%self.cfg.checkpoint_step==0:
   archive=self.storage_plan['numbered_checkpoint_archive'] if self.storage_plan and epoch%2==0 else None
   save_numbered_checkpoint(self.output_dir/f'checkpoint{epoch:04}.pth',state,archive)
 def optimizer_updates(self):
  # The first backbone parameter participates in every batch; read Adam's existing counter without hooks.
  name,parameter=next(self.model.named_parameters()); assert parameter.requires_grad
  return name,int(self.optimizer.state.get(parameter,{}).get('step',0))
 def fit(self,stop_after=None,validation_recovery_only=False):
  self.train(); assert self.device.type=='cuda' and self.ema and self.scaler and self.scaler.is_enabled()
  training_backend=backend_flags()
  self.output_dir.mkdir(parents=True,exist_ok=True); (self.output_dir/'image_selection').mkdir(exist_ok=True); (self.output_dir/'eval').mkdir(exist_ok=True)
  if self.load_record: write_json(self.output_dir/'pretrained_load.json',self.load_record)
  write_json(self.output_dir/'resolved_config.json',self.resolved_config)
  write_json(self.output_dir/'runtime_transforms.json',{'train':repr(self.train_dataloader.dataset._transforms),'val':repr(self.val_dataloader.dataset._transforms)})
  self.manifest=[r for r in json.loads((ROOT/'data/derived/difficult_manifest.json').read_text()) if r['split']=='val']; assert len(self.manifest)==636
  base_ds=get_coco_api_from_dataset(self.val_dataloader.dataset)
  # PyTorch DataLoader derives worker seeds from this run's explicitly seeded parent RNG stream.
  write_json(self.output_dir/'runtime.json',dict(self.metadata,python=sys.version,trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),total_parameters=sum(p.numel() for p in self.model.parameters()),checkpoint_step=self.cfg.checkpoint_step,torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,optimizer_groups=[{'lr':g['lr'],'weight_decay':g['weight_decay'],'parameters':sum(p.numel() for p in g['params'])} for g in self.optimizer.param_groups],train_samples=len(self.train_dataloader.dataset),train_batches=len(self.train_dataloader),train_batch=self.train_dataloader.batch_size,val_samples=len(self.val_dataloader.dataset),val_batch=self.val_dataloader.batch_size,worker_seed='PyTorch DataLoader base_seed from seeded torch RNG; builtin seeds random, torch, NumPy',ema_decay=self.ema.decay,ema_warmups=self.ema.warmups))
  if hasattr(self,'restore_rng'): set_rng(self.restore_rng)
  if self.pending is not None:
   pending_epoch=self.pending['epoch']; self.validate_and_save(pending_epoch,self.pending['train_stats'],base_ds)
   if validation_recovery_only: return
  else:
   assert not validation_recovery_only, 'Recovery-only requires a pending-validation checkpoint'
  for epoch in range(self.last_epoch+1,self.cfg.epoches):
   assert backend_flags()==training_backend, 'Evaluation must restore the original training settings'
   self.status('training',epoch); torch.cuda.reset_peak_memory_stats()
   before=self.ema.updates; step_parameter,optimizer_before=self.optimizer_updates(); start=time.time()
   stats=train_one_epoch(self.model,self.criterion,self.train_dataloader,self.optimizer,self.device,epoch,self.cfg.clip_max_norm,print_freq=self.cfg.log_step,ema=self.ema,scaler=self.scaler)
   assert self.ema.updates-before==len(self.train_dataloader)
   self.lr_scheduler.step(); self.last_epoch=epoch
   _,optimizer_after=self.optimizer_updates(); actual_updates=optimizer_after-optimizer_before
   stats.update(epoch_seconds=time.time()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),scaler_scale=self.scaler.get_scale(),optimizer_counter_parameter=step_parameter,optimizer_updates_epoch=actual_updates,optimizer_updates_total=optimizer_after,amp_skipped_updates_epoch=len(self.train_dataloader)-actual_updates)
   self.pending={'epoch':epoch,'train_stats':stats}; self.status('saving_pre_validation',epoch); self.save_native(epoch)
   if self.stage=='smoke': atomic_torch(self.output_dir/f'pending_epoch{epoch:04}.pth',self.state_dict(epoch))
   self.validate_and_save(epoch,stats,base_ds)
   if stop_after is not None and epoch+1>=stop_after:
    self.status('smoke_intentional_pause',epoch); return
  self.status('training_complete_pending_final_evaluation',self.last_epoch)
 def validate_and_save(self,epoch,train_stats,base_ds):
  self.status('validation',epoch); collector=PredictionCollector()
  # Capture uses the exact EMA FP32 predictions also consumed by the official COCO evaluator.
  with evaluation_backend() as backend_record:
   test_stats,coco=evaluate(self.ema.module,self.criterion,self.postprocessor,self.val_dataloader,base_ds,self.device,self.output_dir,prediction_observer=collector)
  rng=rng_state(); ema_before=digest_state(self.ema.module) if self.stage=='smoke' else None
  rows,boxes=prediction_rows(self.manifest,collector.predictions); candidate=select_threshold(rows)
  seq=self.sequence+1; candidate.update(self.metadata,epoch=epoch,epoch_1based=epoch+1,validation_sequence=seq,box_metrics=test_stats['coco_eval_bbox'],validation_images=len(rows))
  history_dir=self.output_dir/'image_selection/history'; history_dir.mkdir(exist_ok=True)
  # Per-sequence files are idempotent after interruption; a complete val is required for a candidate.
  previous=self.selection
  improved=previous is None or rank(candidate)>rank(previous)
  if improved:
   rel=f'image_selection/ema_seq{seq:04}_epoch{epoch:04}.pth'; path=self.output_dir/rel
   snapshot={'model':{k:v.detach().cpu().clone() for k,v in self.ema.module.state_dict().items()},'metadata':dict(candidate,ema_updates=self.ema.updates)}
   atomic_torch(path,snapshot); candidate.update(checkpoint=rel,checkpoint_sha256=sha256(path),ema_updates=self.ema.updates)
   self.selection=copy.deepcopy(candidate)
   write_json(self.output_dir/'image_selection/best.json',self.selection)
   write_json(self.output_dir/f'image_selection/val_seq{seq:04}.json',rows)
   write_json(self.output_dir/f'image_selection/boxes_seq{seq:04}.json',boxes)
  history_path=history_dir/f'{seq:04}.json'
  if history_path.exists():
   committed=json.loads(history_path.read_text())
   assert all(committed[k]==candidate[k] for k in ['epoch','threshold','TP','TN','FP','FN','F1']), 'Pending-validation replay differed from committed result'
   candidate=committed; improved=committed['selected']
  else:
   write_json(history_path,dict(candidate,selected=improved))
  box_ap=test_stats['coco_eval_bbox'][0]; box_improved='coco_eval_bbox' not in self.best_stat or box_ap>self.best_stat['coco_eval_bbox']
  if box_improved: self.best_stat={'epoch':epoch,'coco_eval_bbox':box_ap}
  self.sequence=seq; self.pending=None
  # No extra RNG draws from selection, file I/O, or tensor copies leak to subsequent training.
  set_rng(rng)
  if ema_before is not None: assert ema_before==digest_state(self.ema.module)
  self.status('saving_post_validation',epoch)
  if box_improved:
   atomic_torch(self.output_dir/'best_box.pth',self.state_dict(epoch))
   write_json(self.output_dir/'best_box.json',dict(epoch=epoch,box_ap=box_ap,checkpoint_sha256=sha256(self.output_dir/'best_box.pth'),ema=True))
  self.save_native(epoch)
  torch.save(coco.coco_eval['bbox'].eval,self.output_dir/'eval/latest.pth')
  if epoch%50==0: torch.save(coco.coco_eval['bbox'].eval,self.output_dir/f'eval/{epoch:03}.pth')
  record=dict(epoch=epoch,validation_sequence=seq,train=train_stats,official=test_stats,best_stat=self.best_stat,image_candidate=candidate,image_improved=improved,evaluation_backend_record=backend_record,timestamp=now())
  write_json(self.output_dir/f'epoch_{epoch:04}.json',record)
  with (self.output_dir/'log.txt').open('a') as f: f.write(json.dumps(record)+'\n')
  print('PROTOCOL_EPOCH',json.dumps(record),flush=True)

def main():
 p=argparse.ArgumentParser(); p.add_argument('-c','--config',required=True); p.add_argument('-t','--tuning'); p.add_argument('-r','--resume'); p.add_argument('--stage',choices=['smoke','formal'],required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--stop-after',type=int); p.add_argument('--validation-recovery-only',action='store_true'); a=p.parse_args()
 # The authorized run identity must agree with the actual RNG seed, including engineering runs.
 assert a.seed == 2  # This entry uses the recorded seed-specific trainer.
 assert bool(a.tuning)!=bool(a.resume)
 dist.init_distributed(); dist.set_seed(a.seed)
 cfg=YAMLConfig(a.config,tuning=a.tuning,resume=a.resume,use_amp=True)
 if a.stage=='formal':
  assert cfg.epoches==72 and a.stop_after is None and not a.validation_recovery_only

 solver=ProtocolSolver(cfg,a.stage,a.seed); solver.fit(a.stop_after,a.validation_recovery_only)
if __name__=='__main__': main()
