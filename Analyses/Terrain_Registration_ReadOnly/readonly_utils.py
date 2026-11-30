"""Read-only analysis utilities. No training or checkpoint-writing operations."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / 'analysis_outputs'
CACHE = ROOT / 'analysis_cache'
SOURCE_SHA = 'dece6015fbb068284d46264deea23ff8ac0536affe0c6ccc2ebdf63cccb46573'
CORE_SHA = 'b722b2f597a4767880a110eecbedc2c1813bddf99e501341655b0a6ffb7b9ee4'
SCORE_ATOL = 1e-5
SCORE_RTOL = 1e-5
BATCH_SIZE = 16
EXPECTED_N = 800
EXPECTED_POSITIVE = 71
GROUPS = ('zero_mask', 'positive_mask_up_to_5pct', '(5%,10%]', '(10%,20%]', '(20%,100%]')

class AnalysisError(RuntimeError):
    pass

def now():
    return datetime.now(timezone.utc).isoformat()

def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def canonical_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise AnalysisError('CSV没有表头：'+str(path))
        rows = list(reader)
    if not rows:
        raise AnalysisError('CSV没有数据：'+str(path))
    return rows

def within(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except (ValueError, OSError):
        return False

def out_path(run, relative):
    run = Path(run).resolve()
    if not within(run, OUTPUTS) or run == OUTPUTS.resolve():
        raise AnalysisError('输出必须位于本分析包的analysis_outputs独立run内。')
    target = (run / relative).resolve()
    if not within(target, run):
        raise AnalysisError('禁止输出路径越界：'+str(relative))
    return target

def write_json(run, relative, obj):
    path = out_path(run, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def write_csv(run, relative, rows):
    rows = list(rows)
    if not rows:
        raise AnalysisError('拒绝写出空结果表：'+str(relative))
    path = out_path(run, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write_text(run, relative, text):
    path = out_path(run, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as f:
        f.write(text)

def file_record(path):
    path = Path(path).resolve()
    st = path.stat()
    return {'path': str(path), 'sha256': sha_file(path), 'size': st.st_size}

def verify_file(record):
    p = Path(record['path'])
    if not p.is_file() or p.stat().st_size != record['size'] or sha_file(p) != record['sha256']:
        raise AnalysisError('只读输入与准备时不一致：'+str(p))

def sample_name(value):
    # Both Windows CSV paths and portable filenames are accepted, never row indices.
    v = str(value).strip().replace('\\', '/')
    return v.rsplit('/', 1)[-1]

def strict_binary(v, where):
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise AnalysisError('标签/预测不是0或1：'+where) from exc
    if x not in (0.0, 1.0):
        raise AnalysisError('标签/预测不是0或1：'+where)
    return int(x)

def finite(v, where):
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise AnalysisError('不能解析数值：'+where) from exc
    if not math.isfinite(x):
        raise AnalysisError('非有限数值：'+where)
    return x

def pick_field(keys, candidates, required=True):
    lookup = {k.strip().lower(): k for k in keys if k is not None}
    for c in candidates:
        if c in lookup:
            return lookup[c]
    if required:
        raise AnalysisError('CSV缺少列，至少需要其一：'+', '.join(candidates))
    return None

def frozen_threshold(artifact):
    if not artifact:
        return None
    if 'fixed_validation_threshold' in artifact:
        return finite(artifact['fixed_validation_threshold'], 'fixed_validation_threshold')
    if 'frozen_validation_threshold' in artifact:
        return finite(artifact['frozen_validation_threshold'], 'frozen_validation_threshold')
    if 'threshold' in artifact and str(artifact.get('threshold_source','')).strip().lower() == 'validation':
        return finite(artifact['threshold'], 'Validation threshold')
    raise AnalysisError('冻结JSON未明确给出Validation阈值，不搜索新阈值。')

def predictions(path, artifact=None, expected_n=EXPECTED_N, expected_positive=EXPECTED_POSITIVE):
    raw = read_csv(path)
    keys = raw[0].keys()
    fn = pick_field(keys, ('filename','image_path','image_filename','file_name','sample_id'))
    yl = pick_field(keys, ('true_label','label','y_true'))
    sc = pick_field(keys, ('anomaly_score','score'))
    pr = pick_field(keys, ('pred_label','y_pred','prediction'))
    th = pick_field(keys, ('frozen_validation_threshold','fixed_validation_threshold'), required=False)
    if not th:
        th = pick_field(keys, ('threshold',), required=False) if artifact else None
    cov = pick_field(keys, ('mask_positive_ratio','positive_ratio','coverage'), required=False)
    artifact_t = frozen_threshold(artifact)
    values = [finite(r[th], 'CSV threshold') for r in raw] if th else []
    if values and any(abs(x-values[0]) > 1e-12 for x in values):
        raise AnalysisError('CSV阈值不是唯一常数。')
    if not values and artifact_t is None:
        raise AnalysisError('缺少冻结Validation阈值：需要CSV冻结阈值列或冻结JSON。')
    threshold = values[0] if values else artifact_t
    if artifact_t is not None and abs(threshold-artifact_t) > 1e-12:
        raise AnalysisError('CSV与冻结JSON的阈值不一致。')
    rows, seen = [], set()
    for r in raw:
        name = sample_name(r[fn])
        if not name or not name.lower().endswith('.h5') or name in seen:
            raise AnalysisError('CSV样本名缺失、重复或不是H5：'+name)
        seen.add(name)
        y = strict_binary(r[yl], name)
        score = finite(r[sc], name)
        pred = strict_binary(r[pr], name)
        if pred != int(score >= threshold):
            raise AnalysisError('CSV预测与其原分数/冻结阈值不一致：'+name)
        row = {'filename':name,'true_label':y,'reference_score':score,'reference_pred':pred}
        if cov:
            ratio = finite(r[cov], 'mask ratio')
            if not 0 <= ratio <= 1 or int(ratio > .05) != y:
                raise AnalysisError('CSV覆盖率或标签规则不一致：'+name)
            row['reference_coverage'] = ratio
        rows.append(row)
    if len(rows) != expected_n or sum(r['true_label'] for r in rows) != expected_positive:
        raise AnalysisError(f'CSV样本构成不符：n={len(rows)} positive={sum(r["true_label"] for r in rows)}；预期{expected_n}/{expected_positive}。')
    return sorted(rows,key=lambda r:r['filename']), threshold

def coverage_group(ratio):
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise AnalysisError('覆盖率必须在0至1。')
    if ratio == 0: return GROUPS[0]
    if ratio <= .05: return GROUPS[1]
    if ratio <= .10: return GROUPS[2]
    if ratio <= .20: return GROUPS[3]
    return GROUPS[4]

def decompose(fusion, weights, center, z_actual, score_actual, terrain_dim=32):
    import numpy as np
    u, w, c, z = [np.asarray(x, dtype=np.float64) for x in (fusion,weights,center,z_actual)]
    s = np.asarray(score_actual,dtype=np.float64)
    if u.ndim!=2 or w.ndim!=2 or c.ndim!=1 or z.ndim!=2 or s.shape!=(len(u),):
        raise AnalysisError('距离分解输入维度不正确。')
    if w.shape[1]!=u.shape[1] or w.shape[0]!=len(c) or z.shape!=(len(u),len(c)) or not 0<terrain_dim<u.shape[1]:
        raise AnalysisError('特征、投影矩阵和中心维度不匹配。')
    if not all(np.isfinite(a).all() for a in (u,w,c,z,s)):
        raise AnalysisError('距离分解输入含非有限数值。')
    b = u[:,:-terrain_dim] @ w[:,:-terrain_dim].T
    t = u[:,-terrain_dim:] @ w[:,-terrain_dim:].T
    d = b-c
    base = np.einsum('ij,ij->i',d,d)
    energy = np.einsum('ij,ij->i',t,t)
    cross = 2*np.einsum('ij,ij->i',d,t)
    delta = energy+cross
    reconstructed = base+delta
    vector_s = np.sum((b+t-c)**2,axis=1)
    return {'base_score_fixed_center_math':base,'terrain_energy':energy,'terrain_cross_term':cross,
            'terrain_delta_math':delta,'recomposed_score_math':reconstructed,
            'projection_max_abs_error':np.max(np.abs(b+t-z),axis=1),
            'score_decomposition_abs_error':np.abs(reconstructed-s),
            'algebraic_closure_abs_error':np.abs(reconstructed-vector_s)}

def compare_scores(reference, actual, threshold):
    import numpy as np
    ref = np.asarray(reference,dtype=np.float64)
    actual = np.asarray(actual,dtype=np.float64)
    if ref.shape!=actual.shape or ref.ndim!=1 or not np.isfinite(actual).all():
        raise AnalysisError('推理分数长度不符或出现非有限值。')
    ok = np.isclose(ref,actual,atol=SCORE_ATOL,rtol=SCORE_RTOL)
    flipped = (ref>=threshold)!=(actual>=threshold)
    return {'score_rows_within_tolerance':int(ok.sum()),'score_rows_outside_tolerance':int((~ok).sum()),
            'prediction_mismatches':int(flipped.sum()),'max_abs_score_error':float(np.max(np.abs(ref-actual))),
            'score_atol':SCORE_ATOL,'score_rtol':SCORE_RTOL,
            'passed':bool(ok.all() and not flipped.any())}

def verify_reference():
    original = ROOT/'reference'/'Full_source_READ_ONLY.txt'
    core = ROOT/'reference_core.py'
    if sha_file(original)!=SOURCE_SHA or sha_file(core)!=CORE_SHA:
        raise AnalysisError('原定义副本哈希不符；不加载不明确的模型代码。')
    manifest = read_json(ROOT/'reference'/'definition_manifest.json')
    left = {n.name:n for n in ast.parse(original.read_text(encoding='utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    right = {n.name:n for n in ast.parse(core.read_text(encoding='utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    declared=[r['name'] for r in manifest['definitions']]
    if len(declared)!=24 or len(set(declared))!=24 or set(right)!=set(declared):
        raise AnalysisError('参考副本的定义清单缺失、重复或增加。')
    # Compare both ASTs with the active Python. Historical AST digests may differ
    # across Python 3.10/3.12 schemas even when the source bytes are identical.
    for name in declared:
        if name not in left or ast.dump(left[name],include_attributes=False)!=ast.dump(right[name],include_attributes=False):
            raise AnalysisError('原定义AST不一致：'+name)
    return {'source_sha256':SOURCE_SHA,'reference_core_sha256':CORE_SHA,'verified_definitions':len(manifest['definitions'])}

def verify_package():
    manifest_path=ROOT/'PACKAGE_HASHES.json'
    if not manifest_path.is_file():raise AnalysisError('缺少分析包完整性清单。')
    records=read_json(manifest_path)
    for relative,digest in records.items():
        path=(ROOT/relative).resolve()
        if not within(path,ROOT) or not path.is_file() or sha_file(path)!=digest:
            raise AnalysisError('分析包文件改变或缺失：'+relative+'；请使用原解压包，不改脚本。')
    return verify_reference()

def is_null_device_for_open(path, platform_name=None):
    """Recognize only explicit null-device spellings, before Path.resolve.

    This exception is for open events only. It never permits rename/remove,
    arbitrary device namespaces, or ordinary paths merely containing NUL.
    The optional platform argument supports cross-platform lexical tests.
    """
    if isinstance(path,int):return False
    try:raw=os.fsdecode(path)
    except (TypeError,ValueError):return False
    platform_name=os.name if platform_name is None else platform_name
    if platform_name=='nt':
        token=raw.replace('/', '\\').casefold()
        return token in ('nul', '\\\\.\\nul', '\\\\.\\nul\\')
    return raw=='/dev/null'

def install_write_guard():
    """Allow Python-mediated writes only in this package's outputs/cache trees."""
    # Keep dependency-created temporary files inside this analysis process's
    # own cache, instead of allowing writes throughout the user's system temp.
    if CACHE.is_symlink():raise AnalysisError('分析缓存目录不能为符号链接。')
    private_tmp=CACHE/'tmp'
    if private_tmp.is_symlink():raise AnalysisError('分析临时目录不能为符号链接。')
    private_tmp.mkdir(parents=True,exist_ok=True)
    import tempfile
    for key in ('TMP','TEMP','TMPDIR'):os.environ[key]=str(private_tmp.resolve())
    tempfile.tempdir=str(private_tmp.resolve())
    allowed=(OUTPUTS.resolve(),CACHE.resolve())
    def check(path,dir_fd=None):
        if isinstance(path,int):return
        try:
            p=Path(os.fsdecode(path))
            if dir_fd not in (None,-1) and not p.is_absolute():
                # POSIX temporary-directory cleanup can use relative unlink
                # against an open directory. Resolve that directory, never
                # grant a blanket exception to all relative paths.
                if os.name!='posix':raise AnalysisError('不能核实相对目录描述符，拒绝写入。')
                try:parent=os.readlink('/proc/self/fd/'+str(dir_fd))
                except OSError as exc:raise AnalysisError('不能核实目录描述符，拒绝写入。') from exc
                p=Path(parent)/p
            p=p.resolve()
        except (TypeError,ValueError):return
        if not any(within(p,x) for x in allowed):
            raise AnalysisError('只读保护阻止写入：'+str(p))
    def audit(event,args):
        if event=='open':
            path,mode,flags=args
            writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            # Dependencies may open os.devnull to discard output. Recognize
            # the null device before Windows Path.resolve maps it to \\.\NUL\.
            if writing and not is_null_device_for_open(path):check(path)
        elif event in ('os.remove','os.rmdir'):
            check(args[0],args[1] if len(args)>1 else None)
        elif event in ('os.mkdir','os.chmod'):
            check(args[0],args[2] if len(args)>2 else None)
        elif event=='os.utime':
            check(args[0],args[3] if len(args)>3 else None)
        elif event=='os.truncate':
            check(args[0])
        elif event in ('os.rename','os.replace','os.link','os.symlink'):
            check(args[0]);check(args[1])
    sys.addaudithook(audit)

def current_run():
    p=OUTPUTS/'CURRENT_RUN.txt'
    if not p.is_file():raise AnalysisError('请先运行 python -B run_project2.py prepare。')
    run=(OUTPUTS/p.read_text(encoding='utf-8').strip()).resolve()
    if not within(run,OUTPUTS) or not run.is_dir():raise AnalysisError('当前run路径无效。')
    return run

def check_inputs_unchanged(records):
    for r in records:verify_file(r)

def safe_model_name(name):
    if name not in ('Full','AuxOn_matched','AuxOff_matched'):
        raise AnalysisError('模型名只允许Full、AuxOn_matched、AuxOff_matched。')
    return name
