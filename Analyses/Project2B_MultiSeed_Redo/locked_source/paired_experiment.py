"""Matched auxiliary-terrain supervision experiment; writes only new run outputs."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
sys.dont_write_bytecode = True
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import uuid
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import reference_core as core
from paired_utils import (PairError,sha_file,canonical_sha,read_json,write_json,write_text,
                          write_csv,read_csv,safe_path,within,stage_seed,verify_reference,
                          package_hashes,load_protocol,check_file_stats,compare_hash_records)

CONDITIONS = ('AuxOn_matched','AuxOff_matched')
FIXED = ('img_size','in_channels','terrain_channel_indices','mask_pixel_threshold',
         'landslide_area_ratio_threshold','latent_dim','dim_h','dropout_rate','batch_size',
         'epochs_ae','lr_ae','weight_decay','slope_weight','gdl_weight','patience_ae',
         'terrain_recon_weight_factor','epochs_svdd','lr_svdd','svdd_lambda','svdd_margin',
         'patience_svdd','center_epsilon','target_recall')

def environment_snapshot():
    import h5py,scipy,sklearn
    return {'python':sys.version,'platform':platform.platform(),'torch':str(torch.__version__),
            'numpy':np.__version__,'h5py':h5py.__version__,'scipy':scipy.__version__,
            'scikit_learn':sklearn.__version__,'cuda_runtime':torch.version.cuda,
            'cuda_available':torch.cuda.is_available(),'cudnn':torch.backends.cudnn.version(),
            'gpu_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'torch_cpu_threads':torch.get_num_threads(),
            'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}

def verify_environment(protocol):
    if environment_snapshot()!=protocol['environment']:
        raise PairError('当前运行环境与 prepare 时不同。请在相同环境运行，或保留旧 run 并 prepare 新 run。')

def seed_everything(seed):
    random.seed(seed); core.set_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        # The same math attention backend is used for both conditions.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

def tensor_state_sha(state):
    h=hashlib.sha256()
    for key in sorted(state):
        tensor=state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()

def save_weights(run, relative, state):
    path=safe_path(run,relative);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp_'+uuid.uuid4().hex)
    torch.save(state, temporary)
    os.replace(temporary,path)
    return sha_file(path)

def load_weights(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def apply_settings(protocol, condition=None):
    core.config=core.Config()
    for key,value in protocol['settings'].items():setattr(core.config,key,value)
    requested=protocol['device']
    if requested=='auto':requested='cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():raise PairError('配置要求 CUDA，但当前环境不可用。')
    core.config.device=torch.device(requested)
    core.config.terrain_loss_weight=protocol['auxiliary_weights'].get(condition,0.2)
    return core.config.device

def collect_manifest(data_root, split, expected_n=None):
    """Strict paired ingestion: same label rule, no silent sample dropping."""
    img_dir=Path(data_root)/'images'/split
    mask_dir=Path(data_root)/'annotations'/split
    if not img_dir.is_dir() or not mask_dir.is_dir():raise PairError('缺少数据目录：'+str(img_dir)+' 或 '+str(mask_dir))
    paths=sorted(p for p in img_dir.iterdir() if p.is_file() and p.name.endswith('.h5') and 'image' in p.name)
    if not paths:raise PairError('未找到 HDF5：'+str(img_dir))
    rows=[]
    for index,path in enumerate(paths,1):
        mask=mask_dir/path.name.replace('image','mask')
        if not mask.is_file():raise PairError('缺少配对掩膜：'+str(mask))
        image=core.prepare_image_shape(core.read_h5_image(path)); raw=core.read_h5_mask_raw(mask)
        if not np.isfinite(image).all() or not np.isfinite(raw).all():raise PairError('存在非有限数据：'+path.name)
        if image.shape[1:] != raw.shape:raise PairError('影像与掩膜空间尺寸不同：'+path.name)
        if np.all(image==0):raise PairError('发现全零影像，停止而不自动改样本集合：'+path.name)
        label,ratio,_=core.image_label_from_mask(raw)
        row=dict(filename=path.name,image_path=str(path.resolve()),mask_path=str(mask.resolve()),
                 label=label,mask_positive_ratio=ratio,image_array_sha256=core.array_digest(image),
                 mask_array_sha256=core.array_digest(raw))
        for role,file in [('image',path),('mask',mask)]:
            stat=file.stat();row[role+'_bytes']=stat.st_size;row[role+'_mtime_ns']=stat.st_mtime_ns
        rows.append(row)
        if index%100==0 or index==len(paths):print(f'{split}: {index}/{len(paths)}',flush=True)
    if expected_n is not None and len(rows)!=expected_n:raise PairError(f'{split} 样本数 {len(rows)}，预期 {expected_n}。未筛选样本。')
    if len({r['filename'] for r in rows})!=len(rows):raise PairError('存在重复文件名。')
    if len({r['label'] for r in rows})<2:raise PairError(split+' 必须同时包含两类。')
    return rows

def assert_no_exact_overlap(left,right,label):
    known={r['image_array_sha256']:r['filename'] for r in left}
    overlap=[(known[r['image_array_sha256']],r['filename']) for r in right if r['image_array_sha256'] in known]
    if overlap:raise PairError(label+' 存在完全相同影像数组，停止：'+str(overlap[:5]))

class StrictStore:
    def __init__(self,rows,preload=True):
        self.rows=rows;self.memory=[] if preload else None
        if preload:
            for i in range(len(rows)):self.memory.append(self._read(i))
    def _read(self,index):
        row=self.rows[index]
        image=core.prepare_image_shape(core.read_h5_image(row['image_path']))
        raw=core.read_h5_mask_raw(row['mask_path'])
        if core.array_digest(image)!=row['image_array_sha256'] or core.array_digest(raw)!=row['mask_array_sha256']:
            raise PairError('数据内容与准备时不符：'+row['filename'])
        return image,core.binarize_mask(raw)
    def get(self,index):return self.memory[index] if self.memory is not None else self._read(index)

class StrictDataset(Dataset):
    """Wrap the unchanged original dataset; fail instead of skipping invalid reads."""
    def __init__(self,rows,store,augment=False,normal=False):
        self.rows=rows
        self.base=core.LandslideImageDataset([r['image_path'] for r in rows],[r['mask_path'] for r in rows],
                    np.array([int(r['label']) for r in rows]),use_augmentation=augment,
                    is_training=augment,only_normal=normal,shared_store=store)
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        image,mask,label=self.base[index]
        if image is None or mask is None or label is None:raise PairError('样本读取失败，停止而不跳过。')
        if not torch.isfinite(image).all():raise PairError('预处理后出现非有限值。')
        return image,mask,label,int(self.base.indices[index])

def build_views(train_rows,val_rows,preload):
    train_store=StrictStore(train_rows,preload); val_store=StrictStore(val_rows,preload)
    return {'ae':StrictDataset(train_rows,train_store,augment=True,normal=True),
            'svdd':StrictDataset(train_rows,train_store,augment=True),
            'center':StrictDataset(train_rows,train_store,normal=True),
            'validation':StrictDataset(val_rows,val_store)}

class EpochBatches:
    def __init__(self,dataset,seed,stage,epoch,batch_size,shuffle=False):
        self.dataset=dataset;self.seed=stage_seed(seed,stage,epoch);self.batch_size=batch_size
        self.shuffle=shuffle;self.digest=hashlib.sha256();self.samples=0
    def __iter__(self):
        seed_everything(self.seed)
        generator=torch.Generator().manual_seed(self.seed)
        loader=DataLoader(self.dataset,batch_size=self.batch_size,shuffle=self.shuffle,
                          drop_last=False,num_workers=0,generator=generator,pin_memory=False)
        for images,masks,labels,indices in loader:
            for tensor in (indices,images,masks,labels):
                self.digest.update(tensor.contiguous().numpy().tobytes())
            self.samples+=len(labels)
            yield images,masks,labels,indices
    def proof(self):return dict(input_sha256=self.digest.hexdigest(),stage_seed=self.seed,samples=self.samples)

def prepare(package,config,synthetic=False):
    package=Path(package).resolve();reference=verify_reference(package)
    data_root=Path(config['data_root']).expanduser().resolve()
    if not data_root.is_dir():raise PairError('数据根目录不存在：'+str(data_root))
    if within(package/'runs',data_root):raise PairError('请把实验包放在原始数据根目录之外，以隔离新输出。')
    seed=int(config.get('seed',42))
    if not 0<=seed<2**32:raise PairError('seed 必须在 0 到 2^32-1 内。')
    settings={name:getattr(core.Config,name) for name in FIXED}
    counts={'train':3799,'validation':245,'test':800,'test_positive':71,'test_negative':729}
    if synthetic:
        settings.update(dim_h=4,latent_dim=16,batch_size=2,epochs_ae=2,epochs_svdd=2,patience_ae=10,patience_svdd=15)
        counts={'train':8,'validation':4,'test':4,'test_positive':2,'test_negative':2}
    protocol=dict(version='1.0',mode='SYNTHETIC_SMOKE_ONLY' if synthetic else 'FORMAL_MATCHED_PAIR',
                  seed=seed,data_root=str(data_root),device=config.get('device','auto'),
                  preload_to_ram=bool(config.get('preload_to_ram',True)),settings=settings,
                  expected_counts=counts,auxiliary_weights={'AuxOn_matched':0.2,'AuxOff_matched':0.0},
                  primary_metrics=['ROC_AUC','BA'],reference_source_sha256=reference['original_sha256'],
                  package_hashes=package_hashes(package),
                  selection={'AE':'minimum own-weighted normal-Validation AE objective; min_delta=1e-6',
                             'SVDD':'highest Validation ROC-AUC; min_delta=1e-4',
                             'threshold':'Validation Recall >= 0.85 then minimum FPR; original ROC tie order'},
                  environment=environment_snapshot(),
                  common_controls={'num_workers':0,'batch_order':'stage-and-epoch-local generator',
                    'augmentation_and_dropout_seed':'reset separately for every stage and epoch',
                    'deterministic_algorithms':True,'attention_backend':'math',
                    'normal_centers':'recomputed from each own pretrained encoder; not forced equal'},
                  limitations=['One paired seed does not establish stability across random seeds.',
                    'Both models still receive the same masks for reconstruction weighting; only auxiliary terrain BCE weight differs.',
                    'This estimates the auxiliary-loss configuration effect with the specified validation selection; selected AE epochs may differ.',
                    'No land-cover labels: coverage groups cannot establish bare-ground or riverbed-specific error reduction.',
                    'Exact-content overlap checks do not establish spatial independence.'])
    apply_settings(protocol);seed_everything(seed)
    print('准备阶段只读取 Train 和 Validation；不枚举或读取 Test。',flush=True)
    train=collect_manifest(data_root,'train',counts['train']);val=collect_manifest(data_root,'validation',counts['validation'])
    assert_no_exact_overlap(train,val,'Train/Validation')
    runs=package/'runs'
    if runs.is_symlink():raise PairError('runs 不能是符号链接。')
    runs.mkdir(exist_ok=True)
    run=runs/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);run.mkdir()
    write_csv(run,'train_manifest.csv',train);write_csv(run,'validation_manifest.csv',val)
    protocol['manifest_sha256']={name:sha_file(run/name) for name in ('train_manifest.csv','validation_manifest.csv')}
    seed_everything(seed);ae=core.Autoencoder().cpu()
    protocol['initial_parameter_sha256']=tensor_state_sha(ae.state_dict())
    protocol['initial_checkpoint_sha256']=save_weights(run,'shared_initial_autoencoder.pt',ae.state_dict())
    protocol['parameter_count']=sum(p.numel() for p in ae.parameters())
    del ae;gc.collect()
    protocol['created_utc']=datetime.now(timezone.utc).isoformat()
    write_json(run,'protocol.json',protocol);write_text(run,'PROTOCOL_SHA256.txt',sha_file(run/'protocol.json'))
    write_text(package,'ACTIVE_RUN.txt',run.relative_to(package).as_posix(),replace=True)
    print('已准备：'+str(run),flush=True)
    print('下一步：python run_pair.py train',flush=True)
    return run

def require_finite(value,where):
    if not math.isfinite(float(value)):raise PairError('非有限损失或指标：'+where)

def train_ae(model,views,protocol,run,condition,device):
    cfg=core.config;weight=protocol['auxiliary_weights'][condition]
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr_ae,weight_decay=cfg.weight_decay)
    scheduler=CosineAnnealingWarmRestarts(optimizer,T_0=8,T_mult=2,eta_min=1e-6)
    best=float('inf');best_epoch=0;patience=0;history=[];proofs=[]
    for epoch in range(1,cfg.epochs_ae+1):
        row={'epoch':epoch,'lr':optimizer.param_groups[0]['lr'],'auxiliary_weight':weight}
        for training,view in [(True,'ae'),(False,'validation')]:
            prefix='train' if training else 'validation_normal'
            stage='AE_train' if training else 'AE_validation'
            batches=EpochBatches(views[view],protocol['seed'],stage,epoch,cfg.batch_size,shuffle=training)
            sums=np.zeros(4,dtype=np.float64);count=0
            model.train(training)
            with torch.set_grad_enabled(training):
                for batch_index,(images,masks,labels,_) in enumerate(batches,1):
                    if not training:
                        normal=labels==0
                        if not normal.any():continue
                        images=images[normal];masks=masks[normal]
                    images=images.to(device);masks=masks.to(device)
                    if training:optimizer.zero_grad(set_to_none=True)
                    recon,_,prior=model(images)
                    rec=core.weighted_recon_loss(recon,images,masks,cfg.slope_weight,prior,cfg.terrain_recon_weight_factor)
                    gdl=core.gradient_difference_loss(recon,images)
                    terrain=core.terrain_supervision_loss(prior,masks)
                    # Both graphs include the same terms; only this coefficient differs.
                    total=rec+cfg.gdl_weight*gdl+weight*terrain
                    require_finite(total.item(),f'{condition} AE epoch {epoch}')
                    if training:
                        total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0);optimizer.step()
                    n=len(images);count+=n
                    sums+=n*np.array([total.item(),rec.item(),gdl.item(),terrain.item()])
                    if training and batch_index%50==0:print(f'{condition} AE {epoch}: batch {batch_index}',flush=True)
            if not count:raise PairError('AE 没有正常样本可训练或验证。')
            for metric,value in zip(('total','reconstruction','GDL','terrain_BCE'),sums/count):row[prefix+'_'+metric]=float(value)
            row[prefix+'_n']=count;row[prefix+'_input_sha256']=batches.digest.hexdigest()
            if training:proofs.append(dict(epoch=epoch,**batches.proof()))
        scheduler.step();history.append(row)
        write_csv(run,condition+'/ae_history.csv',history,replace=True)
        val=row['validation_normal_total']
        print(f'{condition} AE {epoch}/{cfg.epochs_ae}: train={row["train_total"]:.6f}, val-normal={val:.6f}',flush=True)
        if val<best-1e-6:
            best=val;best_epoch=epoch;patience=0
            save_weights(run,condition+'/best_autoencoder.pt',model.state_dict())
        else:patience+=1
        if patience>=cfg.patience_ae:break
    model.load_state_dict(load_weights(Path(run)/condition/'best_autoencoder.pt'),strict=True)
    return model,{'best_epoch':best_epoch,'epochs_trained':len(history),'best_own_validation_objective':best},proofs

def evaluate(model,dataset,protocol,stage,threshold=None):
    device=core.config.device;model.eval()
    batches=EpochBatches(dataset,protocol['seed'],stage,0,core.config.batch_size)
    scores=[];labels=[];indices=[];sum_loss=0.;count=0
    with torch.no_grad():
        for images,_,ys,ids in batches:
            dist,*_=model(images.to(device))
            loss,*_=core.svdd_soft_boundary_loss(dist,ys.to(device),core.config.svdd_margin,core.config.svdd_lambda)
            sum_loss+=loss.item()*len(ys);count+=len(ys)
            scores.extend(dist.cpu().numpy().tolist());labels.extend(ys.numpy().tolist());indices.extend(ids.numpy().tolist())
    scores=np.asarray(scores,dtype=np.float64);labels=np.asarray(labels,dtype=np.int64)
    if len(scores)!=len(dataset) or not np.isfinite(scores).all():raise PairError('评估样本不完整或分数非有限。')
    metrics={'ROC_AUC':float(roc_auc_score(labels,scores)),'AP':float(average_precision_score(labels,scores)),
             'objective_loss':sum_loss/max(count,1)}
    if threshold is not None:metrics.update(metrics_at_threshold(labels,scores,threshold))
    return metrics,scores,labels,np.array(indices),batches.proof()

def metrics_at_threshold(labels,scores,threshold):
    pred=(scores>=threshold).astype(np.int64)
    tp=int(((labels==1)&(pred==1)).sum());tn=int(((labels==0)&(pred==0)).sum())
    fn=int((labels==1).sum())-tp;fp=int((labels==0).sum())-tn
    recall=tp/(tp+fn) if tp+fn else 0.;specificity=tn/(tn+fp) if tn+fp else 0.
    precision=tp/(tp+fp) if tp+fp else 0.;denom=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return {'n':len(labels),'TP':tp,'FN':fn,'TN':tn,'FP':fp,'recall':recall,'specificity':specificity,
            'BA':(recall+specificity)/2,'accuracy':(tp+tn)/len(labels),'precision':precision,
            'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'MCC':(tp*tn-fp*fn)/denom if denom else 0.,
            'threshold':float(threshold)}

def choose_validation_threshold(labels,scores,target):
    fpr,tpr,thresholds=roc_curve(labels,scores)
    valid=np.where(tpr>=target)[0]
    index=int(valid[int(np.argmin(fpr[valid]))]) if len(valid) else int(np.argmax(tpr-fpr))
    threshold=float(thresholds[index])
    if not math.isfinite(threshold):raise PairError('验证阈值非有限。')
    return threshold

def train_svdd(model,views,protocol,run,condition,device):
    cfg=core.config
    optimizer=torch.optim.AdamW(model.encoder.parameters(),lr=cfg.lr_svdd,weight_decay=cfg.weight_decay)
    scheduler=CosineAnnealingWarmRestarts(optimizer,T_0=10,T_mult=2,eta_min=1e-6)
    best=-float('inf');best_epoch=0;patience=0;history=[];proofs=[]
    for epoch in range(1,cfg.epochs_svdd+1):
        model.train();batches=EpochBatches(views['svdd'],protocol['seed'],'SVDD_train',epoch,cfg.batch_size,shuffle=True)
        sums=np.zeros(3,dtype=np.float64);count=0
        for batch_index,(images,_,labels,_) in enumerate(batches,1):
            images=images.to(device);labels=labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            dist,*_=model(images)
            total,normal,anomaly=core.svdd_soft_boundary_loss(dist,labels,cfg.svdd_margin,cfg.svdd_lambda)
            require_finite(total.item(),f'{condition} SVDD epoch {epoch}')
            total.backward();torch.nn.utils.clip_grad_norm_(model.encoder.parameters(),max_norm=1.0);optimizer.step()
            n=len(labels);count+=n;sums+=n*np.array([total.item(),normal,anomaly])
            if batch_index%50==0:print(f'{condition} SVDD {epoch}: batch {batch_index}',flush=True)
        val,*_=evaluate(model,views['validation'],protocol,'SVDD_validation')
        row={'epoch':epoch,'lr':optimizer.param_groups[0]['lr'],'train_total':float(sums[0]/count),
             'train_normal_batch_component':float(sums[1]/count),'train_anomaly_batch_component':float(sums[2]/count),
             'validation_ROC_AUC':val['ROC_AUC'],'validation_AP':val['AP'],'validation_loss':val['objective_loss']}
        scheduler.step();history.append(row);proofs.append(dict(epoch=epoch,**batches.proof()))
        write_csv(run,condition+'/svdd_history.csv',history,replace=True)
        print(f'{condition} SVDD {epoch}/{cfg.epochs_svdd}: val AUC={val["ROC_AUC"]:.6f}',flush=True)
        if val['ROC_AUC']>best+1e-4:
            best=val['ROC_AUC'];best_epoch=epoch;patience=0
            save_weights(run,condition+'/best_deep_svdd.pt',model.state_dict())
        else:patience+=1
        if patience>=cfg.patience_svdd:break
    model.load_state_dict(load_weights(Path(run)/condition/'best_deep_svdd.pt'),strict=True)
    return model,{'best_epoch':best_epoch,'epochs_trained':len(history),'best_validation_ROC_AUC':best},proofs

def prediction_rows(rows,scores,labels,indices,threshold):
    output=[]
    for score,label,index in zip(scores,labels,indices):
        original=rows[int(index)];pred=int(score>=threshold)
        output.append(dict(filename=original['filename'],mask_positive_ratio=float(original['mask_positive_ratio']),
                           true_label=int(label),anomaly_score=float(score),frozen_validation_threshold=float(threshold),
                           pred_label=pred,correct=int(pred==label),threshold_source='Validation'))
    return output

def train_pair(package,run):
    protocol=load_protocol(package,run)
    verify_environment(protocol)
    train_rows=read_csv(Path(run)/'train_manifest.csv');val_rows=read_csv(Path(run)/'validation_manifest.csv')
    check_file_stats(train_rows+val_rows)
    if sha_file(Path(run)/'shared_initial_autoencoder.pt')!=protocol['initial_checkpoint_sha256']:raise PairError('共同初始化文件改变。')
    apply_settings(protocol)
    views=build_views(train_rows,val_rows,protocol['preload_to_ram'])
    for condition in CONDITIONS:
        case=Path(run)/condition
        if (case/'FROZEN.json').is_file():
            print(condition+' 已冻结，将核验而不重训。',flush=True);verify_frozen(run,condition,protocol);continue
        if case.exists():
            archive=safe_path(run,'incomplete_attempts/'+condition+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
            archive.parent.mkdir(exist_ok=True)
            case.rename(archive)
            print('已保留未完成现场：'+str(archive)+'；本条件从共同初始化重新训练。',flush=True)
        case.mkdir()
        device=apply_settings(protocol,condition);core.config.save_dir=str(case)
        seed_everything(protocol['seed']);model=core.Autoencoder()
        model.load_state_dict(load_weights(Path(run)/'shared_initial_autoencoder.pt'),strict=True)
        init_sha=tensor_state_sha(model.state_dict())
        if init_sha!=protocol['initial_parameter_sha256']:raise PairError('两组起始参数不相同。')
        write_json(run,condition+'/condition.json',dict(condition=condition,initial_parameter_sha256=init_sha,
                    auxiliary_weight=protocol['auxiliary_weights'][condition],settings=protocol['settings'],
                    train_manifest_sha256=protocol['manifest_sha256']['train_manifest.csv'],
                    validation_manifest_sha256=protocol['manifest_sha256']['validation_manifest.csv']))
        print('\n开始 '+condition+'，地形 BCE 权重='+str(core.config.terrain_loss_weight),flush=True)
        model=model.to(device)
        model,ae_summary,ae_proof=train_ae(model,views,protocol,run,condition,device)
        encoder=copy.deepcopy(model.encoder).cpu();model=model.cpu();del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        svdd=core.DeepSVDD(encoder,center=None).to(device)
        center_batches=EpochBatches(views['center'],protocol['seed'],'center',0,core.config.batch_size)
        # The original center function consumes the original three-tensor format.
        svdd.init_center(((x,m,y) for x,m,y,_ in center_batches),device)
        save_weights(run,condition+'/initial_normal_center.pt',{'center':svdd.center.detach().cpu()})
        svdd,svdd_summary,svdd_proof=train_svdd(svdd,views,protocol,run,condition,device)
        val,scores,labels,indices,_=evaluate(svdd,views['validation'],protocol,'final_validation')
        threshold=choose_validation_threshold(labels,scores,core.config.target_recall)
        val.update(metrics_at_threshold(labels,scores,threshold))
        write_csv(run,condition+'/VALIDATION_predictions.csv',prediction_rows(val_rows,scores,labels,indices,threshold))
        write_csv(run,condition+'/VALIDATION_metrics.csv',[dict(condition=condition,**val)])
        proofs={'AE':ae_proof,'SVDD':svdd_proof,'center_inputs':center_batches.proof()}
        write_json(run,condition+'/input_proofs.json',proofs)
        frozen={'condition':condition,'threshold':threshold,'threshold_source':'Validation',
                'initial_parameter_sha256':init_sha,'ae_selection':ae_summary,'svdd_selection':svdd_summary,
                'validation_metrics':val,'protocol_sha256':sha_file(Path(run)/'protocol.json'),
                'checkpoint_sha256':sha_file(case/'best_deep_svdd.pt'),
                'best_ae_sha256':sha_file(case/'best_autoencoder.pt'),
                'validation_predictions_sha256':sha_file(case/'VALIDATION_predictions.csv'),
                'input_proofs_sha256':sha_file(case/'input_proofs.json'),
                'condition_config_sha256':sha_file(case/'condition.json'),
                'frozen_utc':datetime.now(timezone.utc).isoformat()}
        write_json(run,condition+'/FROZEN.json',frozen)
        write_text(run,condition+'/FROZEN_SHA256.txt',sha_file(case/'FROZEN.json'))
        del svdd,encoder;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    checks=verify_pair(run,protocol)
    if not (Path(run)/'PAIR_READY_FOR_TEST.json').exists():write_json(run,'PAIR_READY_FOR_TEST.json',checks)
    check_file_stats(train_rows+val_rows)
    print('\n两组已完成验证并冻结。下一步：python run_pair.py test',flush=True)

def verify_frozen(run,condition,protocol):
    case=Path(run)/condition
    frozen=read_json(case/'FROZEN.json')
    if sha_file(case/'FROZEN.json')!=(case/'FROZEN_SHA256.txt').read_text().strip():raise PairError('冻结记录改变：'+condition)
    checks={'best_deep_svdd.pt':'checkpoint_sha256','best_autoencoder.pt':'best_ae_sha256',
            'VALIDATION_predictions.csv':'validation_predictions_sha256','input_proofs.json':'input_proofs_sha256',
            'condition.json':'condition_config_sha256'}
    for file,field in checks.items():
        if sha_file(case/file)!=frozen[field]:raise PairError('冻结后文件内容改变：'+condition+'/'+file)
    if frozen['protocol_sha256']!=sha_file(Path(run)/'protocol.json'):raise PairError('协议与冻结模型不对应。')
    if frozen['initial_parameter_sha256']!=protocol['initial_parameter_sha256']:raise PairError('初始化记录不一致。')
    return frozen

def verify_pair(run,protocol):
    freezes={c:verify_frozen(run,c,protocol) for c in CONDITIONS}
    configs={c:read_json(Path(run)/c/'condition.json') for c in CONDITIONS}
    left,right=[configs[c] for c in CONDITIONS]
    if {k:v for k,v in left.items() if k not in ('condition','auxiliary_weight')}!={k:v for k,v in right.items() if k not in ('condition','auxiliary_weight')}:
        raise PairError('两组条件配置存在监督权重以外的差别。')
    proofs=[read_json(Path(run)/c/'input_proofs.json') for c in CONDITIONS]
    comparisons,errors=compare_hash_records(*proofs)
    if proofs[0]['center_inputs']!=proofs[1]['center_inputs']:errors.append('center input mismatch')
    if errors:raise PairError('配对条件核验失败：'+str(errors))
    return dict(matched=True,initial_parameter_sha256=protocol['initial_parameter_sha256'],
                only_condition_difference='auxiliary terrain BCE coefficient: 0.2 vs 0.0',
                shared_epoch_input_comparisons=comparisons,
                frozen_json_sha256={c:sha_file(Path(run)/c/'FROZEN.json') for c in CONDITIONS},
                note='AE/SVDD early stopping and selected epochs may differ under the same selection rules.')

def test_pair(package,run):
    protocol=load_protocol(package,run)
    verify_environment(protocol)
    ready=Path(run)/'PAIR_READY_FOR_TEST.json'
    if not ready.is_file():raise PairError('两组尚未全部训练并冻结，请先 train。')
    verified=verify_pair(run,protocol)
    if read_json(ready)!=verified:raise PairError('配对冻结记录与准备测试标记不一致。')
    if (Path(run)/'TEST_STARTED.json').exists():raise PairError('本 run 已启动过 Test。请保留现场；不自动重测或覆盖。')
    apply_settings(protocol)
    counts=protocol['expected_counts']
    # Test is first enumerated here, after BOTH conditions are frozen.
    rows=collect_manifest(protocol['data_root'],'test',counts['test'])
    if sum(int(r['label']) for r in rows)!=counts['test_positive']:raise PairError('Test 正例数与冻结预期不同。')
    known=read_csv(Path(run)/'train_manifest.csv')+read_csv(Path(run)/'validation_manifest.csv')
    assert_no_exact_overlap(known,rows,'Train+Validation/Test')
    write_csv(run,'test_manifest.csv',rows)
    write_json(run,'TEST_STARTED.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
               'test_manifest_sha256':sha_file(Path(run)/'test_manifest.csv'),
               'frozen_json_sha256':verified['frozen_json_sha256']})
    store=StrictStore(rows,protocol['preload_to_ram']);dataset=StrictDataset(rows,store)
    summary=[]
    for condition in CONDITIONS:
        frozen=verify_frozen(run,condition,protocol);device=apply_settings(protocol,condition)
        seed_everything(protocol['seed'])
        model=core.DeepSVDD(core.Encoder(),center=None)
        model.load_state_dict(load_weights(Path(run)/condition/'best_deep_svdd.pt'),strict=True);model=model.to(device)
        metrics,scores,labels,indices,proof=evaluate(model,dataset,protocol,'frozen_test',frozen['threshold'])
        write_csv(run,condition+'/FINAL_TEST_predictions.csv',prediction_rows(rows,scores,labels,indices,frozen['threshold']))
        write_csv(run,condition+'/FINAL_TEST_metrics.csv',[dict(condition=condition,**metrics)])
        write_json(run,condition+'/TEST_input_proof.json',proof)
        summary.append(dict(condition=condition,**metrics))
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    proofs=[read_json(Path(run)/c/'TEST_input_proof.json') for c in CONDITIONS]
    if proofs[0]!=proofs[1]:raise PairError('两组 Test 输入未完全匹配。')
    verify_pair(run,protocol);check_file_stats(rows)
    write_csv(run,'FINAL_TEST_summary.csv',summary)
    write_json(run,'TEST_COMPLETE.json',{'test_manifest_sha256':sha_file(Path(run)/'test_manifest.csv'),
                    'prediction_sha256':{c:sha_file(Path(run)/c/'FINAL_TEST_predictions.csv') for c in CONDITIONS},
                    'summary_sha256':sha_file(Path(run)/'FINAL_TEST_summary.csv'),
                    'completed_utc':datetime.now(timezone.utc).isoformat()})
    print('Test 已完成，模型和阈值均未更新。',flush=True)
    from paired_report import create_report
    create_report(run)
