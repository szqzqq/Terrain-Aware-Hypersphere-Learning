"""Standard-library protocol and file helpers; original evidence is read only."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import uuid
from contextlib import contextmanager

class PairError(RuntimeError):
    pass

@contextmanager
def operation_lock(run):
    """An OS-released lock prevents concurrent restarts or mixed writes."""
    path=safe_path(run,'.operation.lock')
    with path.open('a+b') as stream:
        stream.seek(0,2)
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:raise PairError('本 run 已有进程运行，请保留正在运行的窗口。') from exc
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def within(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())

def safe_path(root, relative):
    root = Path(root).resolve()
    raw = root / relative
    if not within(raw, root) or any(p.is_symlink() for p in [raw, *raw.parents] if within(p, root)):
        raise PairError('输出路径越界或包含符号链接：' + str(raw))
    return raw

def write_text(root, relative, text, replace=False):
    path = safe_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if replace else 'x', encoding='utf-8', newline='') as stream:
        stream.write(text)
    return path

def write_json(root, relative, value, replace=False):
    return write_text(root, relative, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), replace)

def write_csv(root, relative, rows, fields=None, replace=False):
    rows = list(rows)
    path = safe_path(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields or (rows[0].keys() if rows else []))
    with path.open('w' if replace else 'x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    return path

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def stage_seed(seed, stage, epoch=0):
    # Independent of losses, elapsed epochs in another stage, and condition order.
    message = f'paired-v1|{seed}|{stage}|{epoch}'.encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], 'little')

def verify_reference(package):
    package = Path(package)
    manifest = read_json(package / 'reference/definition_manifest.json')
    source = package / 'reference/Full_source_READ_ONLY.txt'
    if sha_file(source) != manifest['original_sha256']:
        raise PairError('参考 Full 源码副本哈希改变。')
    original = {n.name:n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    copied_nodes = [n for n in ast.parse((package/'reference_core.py').read_text(encoding='utf-8-sig')).body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    copied = {n.name:n for n in copied_nodes}
    expected = {'Config','set_seed','normalize_channel_indices','read_h5_image','read_h5_mask_raw',
                'binarize_mask','image_label_from_mask','prepare_image_shape','normalize_image_per_band',
                'resize_image_mask_if_needed','array_digest','SharedH5Store','LandslideImageDataset',
                'ResConvBlock','SpectralTransformerBlock','TerrainPriorExtractor','Encoder','Decoder',
                'Autoencoder','DeepSVDD','gradient_difference_loss','weighted_recon_loss',
                'terrain_supervision_loss','svdd_soft_boundary_loss'}
    declared = [record['name'] for record in manifest['definitions']]
    if set(declared)!=expected or len(declared)!=len(expected):
        raise PairError('参考定义清单缺失、重复或增加了未声明项目。')
    if set(copied)!=expected or len(copied_nodes)!=len(expected):
        raise PairError('参考副本的定义缺失、重复或增加了未声明项目。')
    # AST schemas differ across Python releases (e.g. type_params since 3.12).
    # Parse BOTH texts with the active interpreter, then compare their trees.
    # The original source byte hash above remains mandatory; no check is bypassed.
    # Historical ast_sha256 values remain metadata from the build interpreter.
    for name in declared:
        if name not in original or ast.dump(original[name],include_attributes=False)!=ast.dump(copied[name],include_attributes=False):
            raise PairError('参考定义未保持一致：' + name)
    return manifest

def package_hashes(package):
    package = Path(package)
    names = ['reference_core.py','paired_experiment.py','paired_utils.py','paired_report.py','run_pair.py',
             'reference/Full_source_READ_ONLY.txt','reference/definition_manifest.json']
    return {name:sha_file(package/name) for name in names}

def check_package_hashes(package, expected):
    for name, digest in expected.items():
        if sha_file(Path(package)/name) != digest:
            raise PairError('实验冻结后程序内容发生变化：' + name + '。请保留旧结果，在新 run 运行。')

def resolve_run(package, supplied=None):
    package = Path(package).resolve()
    if supplied:
        run = Path(supplied).expanduser().resolve()
    else:
        marker = package / 'ACTIVE_RUN.txt'
        if not marker.is_file():
            raise PairError('请先运行 python run_pair.py prepare。')
        run = (package / marker.read_text(encoding='utf-8').strip()).resolve()
    runs = package / 'runs'
    if not within(run, runs) or run == runs or not run.is_dir() or run.is_symlink():
        raise PairError('只接受本包 runs 内的独立实验目录。')
    return run

def load_protocol(package, run):
    path = Path(run)/'protocol.json'
    expected = (Path(run)/'PROTOCOL_SHA256.txt').read_text().strip()
    if sha_file(path) != expected:
        raise PairError('protocol.json 在准备后发生变化。请新建 run。')
    protocol = read_json(path)
    check_package_hashes(package, protocol['package_hashes'])
    for name, digest in protocol['manifest_sha256'].items():
        if sha_file(Path(run)/name) != digest:
            raise PairError('冻结数据清单改变：' + name)
    return protocol

def check_file_stats(records):
    for row in records:
        for role in ('image','mask'):
            path = Path(row[role+'_path'])
            stat = path.stat()
            if stat.st_size != int(row[role+'_bytes']) or stat.st_mtime_ns != int(row[role+'_mtime_ns']):
                raise PairError('准备后数据文件大小或修改时间发生变化：' + str(path))

def compare_hash_records(on, off):
    """Each shared epoch must see exactly the same input tensors and order."""
    errors=[]; comparisons=[]
    for stage in ('AE','SVDD'):
        a={int(r['epoch']):r for r in on[stage]}; b={int(r['epoch']):r for r in off[stage]}
        for epoch in sorted(set(a)&set(b)):
            good=all(a[epoch][k]==b[epoch][k] for k in ('input_sha256','stage_seed','samples'))
            comparisons.append(dict(stage=stage,epoch=epoch,matched=good,input_sha256_on=a[epoch]['input_sha256'],input_sha256_off=b[epoch]['input_sha256']))
            if not good:errors.append(f'{stage} epoch {epoch}: input mismatch')
        if not set(a)&set(b):errors.append(stage+': no common epoch')
    return comparisons, errors
