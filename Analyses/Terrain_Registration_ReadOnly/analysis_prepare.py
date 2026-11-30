"""Preparation, provenance and protected outputs for project 2; no training."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
import os
from pathlib import Path
PACKAGE=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['MPLCONFIGDIR']=str(PACKAGE/'analysis_cache'/'matplotlib')
os.environ['CUDA_CACHE_PATH']=str(PACKAGE/'analysis_cache'/'cuda')
os.environ['TORCH_HOME']=str(PACKAGE/'analysis_cache'/'torch')
os.environ['TRITON_CACHE_DIR']=str(PACKAGE/'analysis_cache'/'triton')
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(PACKAGE/'analysis_cache'/'inductor')
import argparse
import gc
import json
import uuid
import zipfile
import traceback
from datetime import datetime
from readonly_utils import *

def config():
    path=ROOT/'analysis_config.json'
    if not path.is_file():raise AnalysisError('请先运行 python -B configure_project2.py。')
    c=read_json(path)
    if c.get('analysis_version')!='1.0':raise AnalysisError('分析配置版本不符。')
    if c.get('device') not in ('auto','cpu','cuda','cuda:0'):raise AnalysisError('device只支持auto、cpu或cuda:0。')
    if not c.get('models'):raise AnalysisError('没有配置模型。')
    names=[]
    for m in c['models']:
        names.append(safe_model_name(m['name']))
        expected='original_full' if m['name']=='Full' else 'matched_pair'
        if m['profile']!=expected:raise AnalysisError('模型与推理配置不对应。')
        for k in ('checkpoint','predictions_csv'):
            if not Path(m[k]).is_file() or within(m[k],OUTPUTS):raise AnalysisError('输入文件缺失或位于新输出区：'+str(m[k]))
        if Path(m['checkpoint']).suffix.lower() not in ('.pt','.pth'):
            raise AnalysisError('权重应为原.pt或.pth文件。')
        if Path(m['predictions_csv']).suffix.lower()!='.csv':raise AnalysisError('逐样本预测应为CSV，不是xlsx汇总表。')
    if len(set(names))!=len(names):raise AnalysisError('模型重复。')
    for k in ('image_dir','mask_dir'):
        if not Path(c[k]).is_dir() or within(c[k],OUTPUTS):raise AnalysisError('测试数据目录不存在或位于输出区。')
    return c

def setup_writes():
    if OUTPUTS.is_symlink() or CACHE.is_symlink():raise AnalysisError('输出/缓存目录不能为符号链接。')
    OUTPUTS.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    install_write_guard()

def prepare():
    from model_reader import check_environment,environment,raw_sample,load_model
    check_environment()
    reference=verify_package();c=config();setup_writes()
    run=OUTPUTS/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    run.mkdir()
    (OUTPUTS/'CURRENT_RUN.txt').write_text(run.name,encoding='utf-8')
    print('新建独立输出：'+str(run),flush=True)
    try:
        import reference_core as core
        models=[];protected=[];ref_maps=[]
        for m in c['models']:
            artifact=read_json(m['frozen_json']) if m.get('frozen_json') else None
            refs,threshold=predictions(m['predictions_csv'],artifact)
            frozen_rec=file_record(m['frozen_json']) if m.get('frozen_json') else None
            checkpoint_rec=file_record(m['checkpoint']);csv_rec=file_record(m['predictions_csv'])
            if artifact and artifact.get('checkpoint_sha256') and artifact['checkpoint_sha256']!=checkpoint_rec['sha256']:
                raise AnalysisError(m['name']+' 权重哈希与冻结记录不符。')
            if m['name']!='Full':
                expected=read_json(ROOT/'evidence'/m['name']/'FROZEN.json')
                if checkpoint_rec['sha256']!=expected['checkpoint_sha256'] or abs(threshold-expected['threshold'])>1e-12:
                    raise AnalysisError('所选'+m['name']+'不属于已回传的成对运行；请核对目录，不修改权重或阈值。')
            model,_,loaded=load_model(checkpoint_rec['path'],'cpu')
            del model;gc.collect()
            spec={'name':m['name'],'checkpoint':checkpoint_rec,'predictions_csv':csv_rec,
                  'frozen_json':frozen_rec,'threshold':threshold,'profile':m['profile'],
                  'strict_load':loaded}
            models.append(spec);ref_maps.append({r['filename']:r for r in refs})
            protected.extend([checkpoint_rec,csv_rec])
            if frozen_rec:protected.append(frozen_rec)
            print(m['name']+'：严格加载通过，冻结阈值='+str(threshold),flush=True)
        first=ref_maps[0]
        if any(set(x)!=set(first) or any(x[k]['true_label']!=first[k]['true_label'] for k in first) for x in ref_maps[1:]):
            raise AnalysisError('不同模型的CSV样本或标签集合不同。')
        expected={r['filename']:r for r in read_csv(ROOT/'evidence'/'test_manifest.csv')}
        if set(expected)!=set(first):raise AnalysisError('测试样本集合与已核查800例清单不一致。')
        images=Path(c['image_dir']).resolve();masks=Path(c['mask_dir']).resolve()
        found={p.name:p for p in images.iterdir() if p.is_file() and p.suffix=='.h5' and 'image' in p.name}
        if set(found)!=set(first):raise AnalysisError('影像目录与CSV的样本集合不同，不自动筛样本。')
        rows=[]
        for index,name in enumerate(sorted(first),1):
            image_path=found[name].resolve();mask_path=(masks/name.replace('image','mask')).resolve()
            if not within(image_path,images) or not within(mask_path,masks) or not mask_path.is_file():raise AnalysisError('影像/掩膜越界或缺失：'+name)
            image,raw,label,ratio,_=raw_sample(core,image_path,mask_path)
            if label!=first[name]['true_label']:raise AnalysisError('掩膜与CSV标签不一致：'+name)
            image_sha=core.array_digest(image);mask_sha=core.array_digest(raw)
            if image_sha!=expected[name]['image_array_sha256'] or mask_sha!=expected[name]['mask_array_sha256']:
                raise AnalysisError('数据数组与已核查清单不同：'+name+'；不使用替代数据继续。')
            for refs in ref_maps:
                if 'reference_coverage' in refs[name] and abs(refs[name]['reference_coverage']-ratio)>1e-12:
                    raise AnalysisError('CSV覆盖率与原掩膜不一致：'+name)
            im=file_record(image_path);ma=file_record(mask_path);protected.extend([im,ma])
            rows.append({'filename':name,'image_path':str(image_path),'mask_path':str(mask_path),
                         'true_label':label,'mask_positive_ratio':ratio,'image_array_sha256':image_sha,
                         'mask_array_sha256':mask_sha})
            if index%100==0:print(f'只读核对测试数据 {index}/{len(first)}',flush=True)
        write_csv(run,'input_manifest.csv',rows)
        protocol={'version':'1.0','created_utc':now(),'config_sha256':sha_file(ROOT/'analysis_config.json'),
                  'config_snapshot':c,'reference':reference,'environment':environment(),
                  'batch_size':BATCH_SIZE,'expected_n':EXPECTED_N,'expected_positive':EXPECTED_POSITIVE,
                  'mask_pixel_threshold':.05,'landslide_area_ratio_threshold':.05,
                  'models':models,'input_manifest_sha256':sha_file(run/'input_manifest.csv'),
                  'protected_inputs':protected,'preprocessing':'exact archived functions; no augmentation',
                  'score_atol':SCORE_ATOL,'score_rtol':SCORE_RTOL,
                  'analysis_definition':'synthetic co-shift of slope and DEM relative to unchanged optical channels at frozen weights, center and threshold',
                  'limits':['Terrain channels enter both the main backbone and the dedicated terrain branch.',
                            'Synthetic offsets test correspondence sensitivity; they do not measure actual dataset registration errors.',
                            'Reflection-filled borders are part of the stress condition; no terrain-isolated training effect or new-region claim.']}
        check_inputs_unchanged(protected)
        write_json(run,'protocol.json',protocol)
        write_text(run,'PROTOCOL_SHA256.txt',sha_file(run/'protocol.json'))
        write_json(run,'PREPARED.json',{'created_utc':now(),'n':len(rows),'positive':sum(r['true_label'] for r in rows)})
        print('\n准备完成。下一步：python -B run_project2.py run',flush=True)
    except Exception as exc:
        write_json(run,'PREPARE_FAILED.json',{'utc':now(),'error':str(exc),'traceback':''.join(traceback.format_exception(type(exc),exc,exc.__traceback__))})
        raise

def load_protocol():
    run=current_run()
    if not (run/'PREPARED.json').is_file():raise AnalysisError('当前run未完成prepare；请查看status。')
    if sha_file(run/'protocol.json')!=(run/'PROTOCOL_SHA256.txt').read_text().strip():raise AnalysisError('分析协议改变。')
    protocol=read_json(run/'protocol.json')
    if sha_file(ROOT/'analysis_config.json')!=protocol['config_sha256']:raise AnalysisError('分析配置已改变，请prepare新run，不覆盖旧run。')
    if sha_file(run/'input_manifest.csv')!=protocol['input_manifest_sha256']:raise AnalysisError('输入清单改变。')
    return run,protocol

def status():
    print('Python：'+sys.executable)
    print('分析包：'+str(ROOT))
    try:
        run=current_run();print('当前run：'+str(run))
        for n in ('PREPARED','PREPARE_FAILED','STARTED','COMPLETE','FAILED','READONLY_INPUT_AUDIT','REPORT_COMPLETE'):
            p=run/(n+'.json')
            if p.is_file():print('\n'+n+'\n'+json.dumps(read_json(p),ensure_ascii=False,indent=2))
    except AnalysisError as exc:print(str(exc))

def pack():
    run=current_run();setup_writes()
    if not any((run/(n+'.json')).is_file() for n in ('COMPLETE','FAILED','PREPARE_FAILED')):
        raise AnalysisError('当前run尚未完成或记录失败，请等待正在运行的分析。')
    target=out_path(run,'发回_项目2_配准偏差结果.zip')
    if target.exists():print('已有回传包：'+str(target));return
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if p.is_file() and p!=target and p.suffix.lower() not in ('.pt','.pth','.h5','.zip'):
                z.write(p,p.relative_to(run).as_posix())
    print('回传包：'+str(target))
    print('只含新分析结果及协议，不含原HDF5或模型权重。')
    if not (run/'COMPLETE.json').is_file():print('本包是失败排查材料，不是已通过的实验结果。')

