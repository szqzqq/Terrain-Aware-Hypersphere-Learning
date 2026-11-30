"""Load exact archived definitions and frozen tensors for observation only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
import hashlib
import importlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from readonly_utils import (ROOT,AnalysisError,BATCH_SIZE,SCORE_ATOL,SCORE_RTOL,
                            compare_scores,coverage_group,now)

DEPENDENCIES=('numpy','torch','h5py','scipy','tqdm','sklearn','matplotlib')

def check_environment(import_all=False):
    import importlib.util
    missing=[m for m in DEPENDENCIES if importlib.util.find_spec(m) is None]
    if missing:
        raise AnalysisError('当前Python缺少 '+', '.join(missing)+'。先 conda activate landslide，再运行 python -B check_environment.py。本包不安装或升级依赖。')
    if import_all:
        for m in DEPENDENCIES:importlib.import_module(m)

def environment():
    import platform,torch,h5py,scipy,sklearn
    return {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
            'torch':str(torch.__version__),'numpy':np.__version__,'h5py':h5py.__version__,
            'scipy':scipy.__version__,'sklearn':sklearn.__version__,
            'cuda_available':torch.cuda.is_available(),'cuda_runtime':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def state_digest(state):
    h=hashlib.sha256()
    for k in sorted(state):
        t=state[k].detach().cpu().contiguous()
        h.update(k.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()

def load_model(checkpoint,device):
    import torch
    # This is the byte-identical archived inference core, not the original training script.
    core=importlib.import_module('reference_core')
    if Path(core.__file__).resolve()!=ROOT/'reference_core.py':
        raise AnalysisError('加载了其他位置的reference_core，停止。')
    raw=torch.load(checkpoint,map_location='cpu',weights_only=True)
    container='bare_state_dict'
    if isinstance(raw,dict) and not all(isinstance(v,torch.Tensor) for v in raw.values()):
        candidates=[k for k in ('state_dict','model_state_dict') if k in raw and isinstance(raw[k],dict)]
        if len(candidates)!=1:raise AnalysisError('checkpoint不是明确的state_dict；不猜测或改写键名。')
        container=candidates[0];raw=raw[container]
    if not isinstance(raw,dict) or not raw or not all(isinstance(v,torch.Tensor) for v in raw.values()):
        raise AnalysisError('checkpoint未提供完整张量state_dict。')
    if 'center' not in raw:raise AnalysisError('checkpoint缺少center，禁止重新初始化正常中心。请使用最终SVDD权重，不是AE权重。')
    if raw['center'].shape!=(512,) or raw.get('encoder.fc.weight',torch.empty(0)).shape!=(512,1312):
        raise AnalysisError('checkpoint结构与已核对的Full模型不一致；不修改模型兼容。')
    for k,t in raw.items():
        if (t.is_floating_point() and t.dtype!=torch.float32) or not torch.isfinite(t).all():
            raise AnalysisError('权重dtype或数值不符，不自动转换训练参数：'+k)
    core.set_seed(42)
    model=core.DeepSVDD(encoder=core.Encoder(),center=raw['center'])
    model.load_state_dict(raw,strict=True)
    if state_digest(model.state_dict())!=state_digest(raw):raise AnalysisError('严格加载后参数与checkpoint不一致。')
    model=model.to(device)
    model.eval()
    if any(m.training for m in model.modules()):raise AnalysisError('模型未完整进入eval模式。')
    if model.encoder.fc.bias is not None or model.encoder.fc.in_features!=1312:
        raise AnalysisError('最终投影不是原1312维无偏置线性层。')
    return model,core,{'container':container,'state_sha256':state_digest(model.state_dict()),
                       'center_sha256':state_digest({'center':model.center}),
                       'parameter_count':sum(p.numel() for p in model.parameters())}

@contextmanager
def inference_profile(profile):
    import torch
    snapshot={'deterministic':torch.are_deterministic_algorithms_enabled(),
              'benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
              'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32,
              'flash':torch.backends.cuda.flash_sdp_enabled(),'efficient':torch.backends.cuda.mem_efficient_sdp_enabled(),
              'math':torch.backends.cuda.math_sdp_enabled()}
    try:
        if profile=='matched_pair':
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        elif profile!='original_full':raise AnalysisError('未知推理配置。')
        yield
    finally:
        torch.use_deterministic_algorithms(snapshot['deterministic'])
        torch.backends.cudnn.benchmark=snapshot['benchmark']
        torch.backends.cudnn.deterministic=snapshot['cudnn_deterministic']
        torch.backends.cuda.matmul.allow_tf32=snapshot['matmul_tf32']
        torch.backends.cudnn.allow_tf32=snapshot['cudnn_tf32']
        torch.backends.cuda.enable_flash_sdp(snapshot['flash'])
        torch.backends.cuda.enable_mem_efficient_sdp(snapshot['efficient'])
        torch.backends.cuda.enable_math_sdp(snapshot['math'])

def raw_sample(core,image_path,mask_path):
    image=core.prepare_image_shape(core.read_h5_image(str(image_path)))
    raw=core.read_h5_mask_raw(str(mask_path))
    if raw.ndim!=2 or image.shape[1:]!=raw.shape or not np.isfinite(image).all() or not np.isfinite(raw).all():
        raise AnalysisError('影像/掩膜空间尺寸或数值不符：'+str(image_path))
    if np.all(image==0):raise AnalysisError('发现全零影像；不悄悄删样本。')
    label,ratio,mask=core.image_label_from_mask(raw)
    return image,raw,label,ratio,mask

def read_input(core,row):
    image,raw,label,ratio,mask=raw_sample(core,row['image_path'],row['mask_path'])
    if label!=row['true_label'] or abs(ratio-row['mask_positive_ratio'])>1e-12:
        raise AnalysisError('原掩膜标签/覆盖率改变：'+row['filename'])
    if core.array_digest(image)!=row['image_array_sha256'] or core.array_digest(raw)!=row['mask_array_sha256']:
        raise AnalysisError('原影像/掩膜数组改变：'+row['filename'])
    image,mask=core.resize_image_mask_if_needed(image,mask)
    image=core.normalize_image_per_band(image)
    if image.shape!=(14,128,128) or not np.isfinite(image).all():raise AnalysisError('预处理输出不符。')
    return image

