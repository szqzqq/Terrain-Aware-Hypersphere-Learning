# -*- coding: utf-8 -*-
"""Fresh, isolated, matched AuxOn/AuxOff replication controller.

No original run, Full model, or A-E ablation folder is written by this code.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
FILES = [
    'reference_core.py','paired_experiment.py','paired_utils.py',
    'paired_report.py','run_pair.py','reference/Full_source_READ_ONLY.txt',
    'reference/definition_manifest.json'
]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def getcfg():
    return json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))

def worker(seed):
    return ROOT/'replicas'/f'seed_{int(seed)}'

def current_run(folder):
    mark = folder/'ACTIVE_RUN.txt'
    if not mark.is_file():
        return None
    run = (folder/mark.read_text(encoding='utf-8-sig').strip()).resolve()
    if run.parent != (folder/'runs').resolve() or not run.is_dir():
        raise RuntimeError('ACTIVE_RUN points outside the independent worker runs folder')
    return run

def command(folder, *args):
    print('[EXEC]', sys.executable, '-B', *args, 'cwd=',folder,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=folder,check=True)

def ensure_worker(seed, cfg):
    seed = int(seed)
    if seed not in cfg['seeds_new'] or seed == 42:
        raise RuntimeError('The original seed42 is read-only; new seeds must be specified in config.json')
    root = worker(seed)
    original = root/'run_pair.py'
    if root.exists():
        for rel in FILES:
            ref = ROOT/'locked_source'/rel
            dst = root/rel
            if not dst.exists() or sha(dst) != sha(ref):
                raise RuntimeError('Copied original training source differs: '+str(dst))
        worker_cfg = json.loads((root/'config.json').read_text(encoding='utf-8-sig'))
        expected = {'data_root':cfg['data_root'],'seed':seed,'device':cfg['device'],
                    'preload_to_ram':bool(cfg['preload_to_ram'])}
        if worker_cfg != expected:
            raise RuntimeError(f'seed {seed}: worker config changed; do not mutate a prepared run')
        print(f'[PASS] seed {seed}: immutable original source copy verified',flush=True)
        return root
    root.mkdir(parents=True, exist_ok=False)
    for rel in FILES:
        dst = root/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/'locked_source'/rel,dst)
    expected = {'data_root':cfg['data_root'],'seed':seed,'device':cfg['device'],
                'preload_to_ram':bool(cfg['preload_to_ram'])}
    (root/'config.json').write_text(json.dumps(expected,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'[PASS] setup seed {seed}: independent training package created',flush=True)
    return root

def write_once(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)

def val_output(cfg,seed):
    return ROOT/cfg['output_root']/f'seed_{seed}'/'validation'

def test_output(cfg,seed):
    return ROOT/cfg['output_root']/f'seed_{seed}'/'test'

def all_frozen(cfg):
    for seed in cfg['seeds_new']:
        run = current_run(worker(seed))
        if run is None or not (run/'PAIR_READY_FOR_TEST.json').is_file():
            raise RuntimeError(f'seed {seed}: pair not trained and frozen')
        for name in ('AuxOn_matched','AuxOff_matched'):
            if not (run/name/'FROZEN.json').is_file():
                raise RuntimeError(f'seed {seed}: {name} not frozen')
        if not (val_output(cfg,seed)/'manifest.json').is_file():
            raise RuntimeError(f'seed {seed}: Validation shifts not complete')
        if (run/'TEST_STARTED.json').is_file():
            raise RuntimeError(f'seed {seed}: Test was started before the new analysis plan was locked')

def lock_payload(cfg):
    rows = {}
    for seed in cfg['seeds_new']:
        run = current_run(worker(seed))
        rows[str(seed)] = {
            'protocol_sha256':sha(run/'protocol.json'),
            'AuxOn_frozen_sha256':sha(run/'AuxOn_matched'/'FROZEN.json'),
            'AuxOff_frozen_sha256':sha(run/'AuxOff_matched'/'FROZEN.json'),
            'validation_shift_sha256':sha(val_output(cfg,seed)/'predictions_long.csv'),
        }
    return rows

def verify_locked(cfg):
    p=ROOT/'FROZEN_ANALYSIS_PLAN.json'
    if not p.is_file():
        raise RuntimeError('Plan not yet locked. Finish all Validation shifts and run: python -B manage.py lock')
    data=json.loads(p.read_text(encoding='utf-8'))
    if data['new_seeds'] != cfg['seeds_new'] or data['input_config_sha256'] != sha(ROOT/'config.json'):
        raise RuntimeError('Locked plan differs from config.json; do not change inputs after locking')
    if data['per_seed_evidence'] != lock_payload(cfg):
        raise RuntimeError('New paired model/checkpoint or Validation evidence changed after locking')
    return data

def prepare_and_train(seed,cfg):
    root = ensure_worker(seed,cfg)
    run = current_run(root)
    if run is None:
        command(root,'run_pair.py','prepare')
        run=current_run(root)
        if run is None:raise RuntimeError('prepare produced no ACTIVE_RUN')
    if (run/'TEST_STARTED.json').exists():
        raise RuntimeError(f'seed {seed}: this run already read Test; never retrain')
    command(root,'run_pair.py','train')
    print('[PASS] new matched pair frozen:',run)

def evaluate_split(seed,cfg,split):
    root = worker(seed)
    ensure_worker(seed,cfg)
    run = current_run(root)
    if run is None or not (run/'PAIR_READY_FOR_TEST.json').is_file():
        raise RuntimeError(f'seed {seed}: paired training not frozen')
    if split=='test':
        verify_locked(cfg)
        if not (run/'TEST_COMPLETE.json').exists():
            if (run/'TEST_STARTED.json').exists():
                raise RuntimeError('Test was started but not completed; refusing to rerun automatically')
            command(root,'run_pair.py','test')
    out = val_output(cfg,seed) if split=='validation' else test_output(cfg,seed)
    if out.is_dir():
        print('[PASS] output already exists; not overwriting:',out)
        return
    args = ['--package',str(root),'--run',str(run),'--split',split,
            '--output',str(out),'--tolerance',str(cfg['scores_tolerance'])]
    command(ROOT,'shift_eval.py',*args)

def historical_validate(cfg):
    package=Path(cfg['historical_seed42_pair_package'])
    run=Path(cfg['historical_seed42_pair_run'])
    out=val_output(cfg,42)
    if out.is_dir():
        print('[PASS] historical seed42 validation output already exists:',out)
        return
    command(ROOT,'shift_eval.py','--package',str(package),'--run',str(run),
            '--split','validation','--output',str(out),
            '--tolerance',str(cfg['scores_tolerance']))

def lock(cfg):
    all_frozen(cfg)
    path=ROOT/'FROZEN_ANALYSIS_PLAN.json'
    if path.exists():
        verify_locked(cfg)
        print('[PASS] Previous analysis plan already locked and verified')
        return
    plan={
        'locked_utc':datetime.now(timezone.utc).isoformat(),
        'title':'Auxiliary terrain BCE paired-seed sensitivity replication',
        'input_config_sha256':sha(ROOT/'config.json'),
        'new_seeds':cfg['seeds_new'],
        'prior_observed_seed':42,
        'per_seed_evidence':lock_payload(cfg),
        'models':{'AuxOn_matched':0.2,'AuxOff_matched':0.0},
        'conditions':['original']+[f'shift_{d}px_{v}' for d in (1,2,4) for v in ('up','down','left','right')],
        'predefined_primary_analysis':{
            'metric':'ROC_AUC',
            'unit':'one seed-specific matched model pair',
            'baseline':'original',
            'shift_summary':'arithmetic mean across four directions per displacement',
            'pairing':'same seed, same sample/shift, own frozen Validation threshold',
            'effect':'(AuxOn shifted - AuxOn original) - (AuxOff shifted - AuxOff original)',
            'expected_direction':'none assumed',
        },
        'secondary_metrics':['AP','BA','recall','specificity','F1','MCC','flip_rate'],
        'test_policy':'Reusing already-inspected Landslide4Sense Test is exploratory replication; no fresh independent external validation claim.',
        'no_original_full_or_ablation_modification':True,
    }
    write_once(path,plan)
    print('[PASS] Analysis plan locked; Test is now authorized only under this frozen plan:',path)

def status(cfg):
    print('Original seed42 is read-only and is not recreated.')
    print('New seeds:',cfg['seeds_new'])
    for s in cfg['seeds_new']:
        folder=worker(s)
        run=current_run(folder) if folder.is_dir() else None
        def yes(file):return bool(run and (run/file).exists())
        print(f'seed {s}:','prepared='+str(bool(run)), 'frozen='+str(yes('PAIR_READY_FOR_TEST.json')),
              'Val shifts='+str(val_output(cfg,s).is_dir()),
              'original Test='+str(yes('TEST_COMPLETE.json')),
              'Test shifts='+str(test_output(cfg,s).is_dir()))
    print('Analysis plan locked:',(ROOT/'FROZEN_ANALYSIS_PLAN.json').is_file())

def main():
    ap=argparse.ArgumentParser(description='Independent multi-seed paired AuxOn/AuxOff replication')
    ap.add_argument('command',choices=['setup','train','validation','validation42','lock','test','status'])
    ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--all',action='store_true')
    args=ap.parse_args()
    cfg=getcfg()
    original_pkg=Path(cfg['historical_seed42_pair_package']).resolve()
    if ROOT == original_pkg or original_pkg in ROOT.parents:
        raise RuntimeError('The new experiment directory must be outside the original Terrain_Aux_Paired_v1 package')
    seeds=list(map(int,cfg['seeds_new']))
    if len(seeds)!=len(set(seeds)) or 42 in seeds or not seeds:
        raise RuntimeError('seeds_new must contain distinct seeds, without the observed original seed42')
    if args.command == 'status':return status(cfg)
    if args.command == 'validation42':return historical_validate(cfg)
    if args.command == 'lock':return lock(cfg)
    if args.command=='setup' and args.all:
        for seed in seeds:ensure_worker(seed,cfg)
        return
    if args.seed is None or args.seed not in seeds:
        raise RuntimeError('Specify a new seed via --seed 43 (or --all only for setup)')
    if args.command == 'setup':return ensure_worker(args.seed,cfg)
    if args.command == 'train':return prepare_and_train(args.seed,cfg)
    if args.command == 'validation':return evaluate_split(args.seed,cfg,'validation')
    if args.command == 'test':return evaluate_split(args.seed,cfg,'test')

if __name__=='__main__':
    main()
