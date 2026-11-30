"""Command line for the independent paired experiment."""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from paired_utils import PairError,read_json,resolve_run,operation_lock

def main():
    parser=argparse.ArgumentParser(description='Independent matched auxiliary-terrain supervision pair')
    parser.add_argument('command',choices=['prepare','train','test','report','status'])
    parser.add_argument('--run',help='Existing run directory inside this package/runs; defaults to ACTIVE_RUN.txt')
    args=parser.parse_args();package=Path(__file__).resolve().parent
    required=['torch','numpy','h5py','scipy','sklearn','matplotlib','tqdm']
    missing=[name for name in required if importlib.util.find_spec(name) is None]
    if missing:raise PairError('当前 Python 缺少 '+', '.join(missing)+'。请运行 python check_environment.py，并使用原模型训练时的环境。')
    from paired_experiment import prepare,train_pair,test_pair
    if args.command=='prepare':
        if args.run:raise PairError('prepare 总是新建 run，不接受 --run。')
        config_path=package/'config.json'
        if not config_path.is_file():raise PairError('请先运行 python configure_pair.py。')
        prepare(package,read_json(config_path));return 0
    run=resolve_run(package,args.run)
    if args.command=='status':
        print('Run:',run)
        for condition in ('AuxOn_matched','AuxOff_matched'):
            print(condition,'已冻结' if (run/condition/'FROZEN.json').is_file() else '未完成')
        print('Test:','已完成' if (run/'TEST_COMPLETE.json').is_file() else '未完成')
    else:
        with operation_lock(run):
            if args.command=='train':train_pair(package,run)
            elif args.command=='test':test_pair(package,run)
            else:
                from paired_report import create_report
                create_report(run)
    return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (PairError,OSError,ValueError,RuntimeError) as exc:
        print('\n停止：'+str(exc))
        print('保留原模型与已有输出。若需排查，请提供完整报错及 python run_pair.py status 的输出。')
        raise SystemExit(1)
