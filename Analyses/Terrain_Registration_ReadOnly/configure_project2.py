"""Create only this new package's path config; original configs are read-only."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
from readonly_utils import ROOT, AnalysisError, read_json, now, verify_package


def ask_existing(label, value, directory=False):
    path = Path(value)
    while not (path.is_dir() if directory else path.is_file()):
        print('\n'+label+'未在原位置找到：'+str(path))
        raw = input('请输入实际完整路径（不改原文件；回车取消）：').strip().strip('"')
        if not raw:
            raise AnalysisError('未配置；原文件没有修改。')
        path = Path(raw)
    return str(path.resolve())


def main():
    verify_package()
    target = ROOT/'analysis_config.json'
    if target.exists():
        print('本包已有配置，保留该文件。下一步：python -B run_project2.py prepare')
        return
    evidence = read_json(ROOT/'evidence'/'project1_full_verified.json')
    previous = ROOT.parent/'Terrain_Distance_ReadOnly_v1'/'analysis_config.json'
    source = read_json(previous) if previous.is_file() else evidence['config_snapshot']
    full = [m for m in source.get('models', []) if m.get('name') == 'Full']
    if len(full) != 1:
        source = evidence['config_snapshot']; full = source['models']
    m = dict(full[0]); m['profile'] = 'original_full'
    config = {'analysis_version': '1.0', 'created_utc': now(),
              'image_dir': ask_existing('测试影像目录', source['image_dir'], True),
              'mask_dir': ask_existing('测试掩膜目录', source['mask_dir'], True),
              'device': 'auto', 'models': [m]}
    for key, label in [('checkpoint', '项目1已复核的Full权重'),
                       ('predictions_csv', '原Full逐样本预测CSV'),
                       ('frozen_json', '原Full冻结阈值JSON')]:
        m[key] = ask_existing(label, m.get(key) or evidence[key]['path'])
    with target.open('x', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2, allow_nan=False)
    print('\n已在项目2目录新建 analysis_config.json；没有修改项目1配置或原模型。')
    print('下一步：python -B run_project2.py prepare')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('\n停止：'+str(exc)); sys.exit(1)
