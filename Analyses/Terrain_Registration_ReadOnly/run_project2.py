"""Frozen Full inference for synthetic terrain/optical correspondence offsets."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import analysis_prepare as prep  # sets process-local caches before importing torch
import argparse
import gc
import traceback
import numpy as np
from readonly_utils import (ROOT, AnalysisError, BATCH_SIZE, EXPECTED_N, EXPECTED_POSITIVE,
                            now, read_json, read_csv, write_json, write_csv, write_text,
                            sha_file, canonical_sha, file_record, check_inputs_unchanged, verify_package,
                            predictions, compare_scores, current_run, coverage_group)
from registration_ops import conditions, design, shift_terrain, summarize, direction_ranges


def verify_full_binding(config):
    if len(config['models']) != 1 or config['models'][0]['name'] != 'Full':
        raise AnalysisError('项目2只评估项目1已经复核的原Full；不替换模型。')
    m = config['models'][0]
    evidence = read_json(ROOT/'evidence'/'project1_full_verified.json')
    for key in ('checkpoint', 'predictions_csv', 'frozen_json'):
        if not m.get(key) or sha_file(m[key]) != evidence[key]['sha256']:
            raise AnalysisError(key+'与项目1已核查文件的SHA256不符；不加载替代权重或重选阈值。')
    _, threshold = predictions(m['predictions_csv'], read_json(m['frozen_json']))
    if threshold != evidence['threshold']:
        raise AnalysisError('冻结阈值不是项目1原Full阈值，停止。')
    return evidence


def prepare():
    from model_reader import check_environment
    check_environment(); verify_package()
    evidence = verify_full_binding(prep.config())
    prep.prepare()
    run, protocol = prep.load_protocol()
    loaded = protocol['models'][0]['strict_load']
    if loaded != evidence['strict_load']:
        raise AnalysisError('Full加载后的参数、中心或结构记录与项目1不一致。')
    write_json(run, 'REGISTRATION_DESIGN.json', design())
    write_text(run, 'REGISTRATION_DESIGN_SHA256.txt', sha_file(run/'REGISTRATION_DESIGN.json'))
    print('固定设计：原始输入 + 1/2/4像素×上/下/左/右，共13个条件；batch_size=16。')


def valid_design(run):
    p = run/'REGISTRATION_DESIGN.json'
    digest = run/'REGISTRATION_DESIGN_SHA256.txt'
    if not p.is_file() or not digest.is_file():
        raise AnalysisError('项目2设计未准备完成。保留当前run，重新prepare建立新run。')
    if sha_file(p) != digest.read_text().strip() or canonical_sha(read_json(p)) != canonical_sha(design()):
        raise AnalysisError('预定错位设计发生变化，停止。')


def predict(model, x, device):
    import torch
    # Same float32 stack and batch size as the successful project-1 reproduction.
    tensor = torch.stack([torch.tensor(a, dtype=torch.float32) for a in x]).to(device)
    scores = model(tensor)[0].detach().cpu().numpy().copy()
    if scores.shape != (len(x),) or not np.isfinite(scores).all():
        raise AnalysisError('冻结模型未返回有效逐样本分数。')
    return scores.astype(np.float64)


def infer(spec, rows, references, device, run):
    import torch
    from model_reader import load_model, read_input, state_digest, inference_profile
    evidence = read_json(ROOT/'evidence'/'project1_full_verified.json')
    threshold = spec['threshold']; score_map = {}
    with inference_profile('original_full'):
        model, core, loaded = load_model(spec['checkpoint']['path'], device)
        before = state_digest(model.state_dict())
        original_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        center_before = state_digest({'center': model.center})
        if loaded != evidence['strict_load'] or loaded != spec['strict_load']:
            raise AnalysisError('内存模型不等于已冻结原Full。')
        baseline = []; batch_count = 0; shifted_forwards = 0
        error = None
        try:
            with torch.inference_mode():
                print('阶段1：原始输入800例复核；通过前不运行错位测试。', flush=True)
                for start in range(0, len(rows), BATCH_SIZE):
                    batch = rows[start:start+BATCH_SIZE]
                    x = np.stack([read_input(core, r) for r in batch])
                    baseline.extend(predict(model, x, device).tolist())
                    done = min(start+BATCH_SIZE, len(rows))
                    if done % 80 == 0 or done == len(rows):
                        print(f'原始输入复核 {done}/{len(rows)}', flush=True)
                baseline = np.asarray(baseline)
                reproduction = compare_scores([references[r['filename']]['reference_score'] for r in rows],
                                               baseline, threshold)
                baseline_rows = []
                for i, r in enumerate(rows):
                    ref = references[r['filename']]
                    baseline_rows.append({'filename': r['filename'], 'true_label': r['true_label'],
                                          'mask_positive_ratio': r['mask_positive_ratio'],
                                          'reference_score': ref['reference_score'],
                                          'anomaly_score': float(baseline[i]),
                                          'frozen_validation_threshold': threshold,
                                          'reference_pred': ref['reference_pred'],
                                          'pred_label': int(baseline[i] >= threshold)})
                write_json(run, 'Full/baseline_reproduction.json', reproduction)
                write_csv(run, 'Full/baseline_predictions_verified.csv' if reproduction['passed']
                          else 'Full/BASELINE_FAILED.csv', baseline_rows)
                if not reproduction['passed']:
                    raise AnalysisError('原始分数或预测未复现；错位测试未执行，不改权重、阈值或数值容差。')
                if state_digest(model.state_dict()) != before:
                    raise AnalysisError('基线推理后模型状态改变，停止。')
                score_map['baseline'] = baseline
                for c in conditions()[1:]:
                    score_map[c['condition']] = []
                print('原分数及预测复核通过。阶段2：只移动坡度与DEM，光谱和掩膜保持不动。', flush=True)
                for start in range(0, len(rows), BATCH_SIZE):
                    batch = rows[start:start+BATCH_SIZE]
                    x = np.stack([read_input(core, r) for r in batch]); saved = x.copy()
                    for c in conditions()[1:]:
                        shifted = shift_terrain(x, c['dy'], c['dx'])
                        if np.shares_memory(x, shifted) or not np.array_equal(shifted[:, :12], x[:, :12]):
                            raise AnalysisError('输入副本隔离或光谱不变性失败。')
                        score_map[c['condition']].extend(predict(model, shifted, device).tolist())
                        shifted_forwards += len(batch)
                    if not np.array_equal(x, saved):
                        raise AnalysisError('原始预处理输入被改写，停止。')
                    batch_count += 1
                    done = min(start+BATCH_SIZE, len(rows))
                    if done % 80 == 0 or done == len(rows):
                        print(f'已完成 {done}/{len(rows)} 例的全部12种错位；错位推理 {shifted_forwards}/9600', flush=True)
            score_map = {k: np.asarray(v, dtype=np.float64) for k, v in score_map.items()}
            if len(rows) != EXPECTED_N or sum(int(r['true_label']) for r in rows) != EXPECTED_POSITIVE:
                raise AnalysisError('样本构成发生改变。')
            if shifted_forwards != EXPECTED_N*12 or any(v.shape != (EXPECTED_N,) for v in score_map.values()):
                raise AnalysisError('条件或样本结果缺失；不生成不完整结果。')
            table = []
            for c in conditions()[1:]:
                scores = score_map[c['condition']]
                for i, r in enumerate(rows):
                    old = int(baseline[i] >= threshold); new = int(scores[i] >= threshold); y = r['true_label']
                    table.append(dict(c, filename=r['filename'], true_label=y,
                                      mask_positive_ratio=r['mask_positive_ratio'],
                                      coverage_group=coverage_group(r['mask_positive_ratio']),
                                      frozen_validation_threshold=threshold,
                                      baseline_score=float(baseline[i]), anomaly_score=float(scores[i]),
                                      delta_score=float(scores[i]-baseline[i]), baseline_pred=old, pred_label=new,
                                      prediction_flipped=int(old != new), corrected=int(old != y and new == y),
                                      new_error=int(old == y and new != y)))
            write_csv(run, 'Full/shift_predictions.csv', table)
            overall, paired, strata = summarize(rows, score_map, threshold)
            write_csv(run, 'Full/condition_summary.csv', overall)
            write_csv(run, 'Full/paired_error_counts.csv', paired)
            write_csv(run, 'Full/coverage_strata.csv', strata)
            write_csv(run, 'Full/direction_ranges.csv', direction_ranges(overall))
        except Exception as exc:
            error = exc
        finally:
            state_after = state_digest(model.state_dict())
            audit = {'utc': now(), 'loaded': loaded, 'state_before': before, 'state_after': state_after,
                     'center_before': center_before, 'center_after': state_digest({'center': model.center}),
                     'all_parameters_and_buffers_equal': all(torch.equal(original_state[k], v.detach().cpu())
                                                             for k, v in model.state_dict().items()),
                     'model_eval': not any(m.training for m in model.modules()), 'batch_size': BATCH_SIZE,
                     'training': False, 'threshold_search': False, 'center_reestimated': False,
                     'baseline_passed': bool(score_map.get('baseline') is not None),
                     'shifted_sample_forwards': shifted_forwards,
                     'shift_batches_completed': batch_count,
                     'input_memory_copies': True, 'optical_channels_unchanged': True,
                     'mask_and_image_labels_unchanged': True}
            audit['passed'] = bool(audit['state_before'] == audit['state_after']
                                   and audit['center_before'] == audit['center_after']
                                   and audit['all_parameters_and_buffers_equal'] and audit['model_eval'])
            write_json(run, 'Full/model_and_input_audit.json', audit)
            if not audit['passed']:
                error = AnalysisError('模型参数、缓冲量、中心或eval状态不变性审查失败；本次结果无效。')
            del model, original_state
            gc.collect()
        if error is not None:
            raise error


def run_analysis():
    from model_reader import check_environment, environment
    check_environment(); verify_package()
    run, protocol = prep.load_protocol(); valid_design(run); prep.setup_writes()
    if (run/'STARTED.json').exists():
        raise AnalysisError('当前run已经开始或完成，禁止覆盖。失败时保留它，再prepare新run。')
    if environment() != protocol['environment']:
        raise AnalysisError('当前环境与prepare不同；请使用同一landslide环境。')
    verify_full_binding(protocol['config_snapshot'])
    check_inputs_unchanged(protocol['protected_inputs'])
    rows = read_csv(run/'input_manifest.csv')
    for row in rows:
        row['true_label'] = int(row['true_label']); row['mask_positive_ratio'] = float(row['mask_positive_ratio'])
    import torch
    requested = protocol['config_snapshot']['device']
    device = 'cuda:0' if requested == 'auto' and torch.cuda.is_available() else ('cpu' if requested == 'auto' else requested)
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise AnalysisError('CUDA不可用，不安装或修改环境。')
    spec = protocol['models'][0]
    refs, threshold = predictions(spec['predictions_csv']['path'], read_json(spec['frozen_json']['path']))
    if threshold != spec['threshold']:
        raise AnalysisError('冻结阈值与准备记录不同。')
    write_json(run, 'STARTED.json', {'utc': now(), 'device': device, 'conditions': 13,
                                    'threshold': threshold, 'training': False,
                                    'registration_design_sha256': sha_file(run/'REGISTRATION_DESIGN.json')})
    error = None; readonly_ok = False
    try:
        infer(spec, rows, {r['filename']: r for r in refs}, device, run)
    except Exception as exc:
        error = exc
    finally:
        try:
            check_inputs_unchanged(protocol['protected_inputs']); verify_package(); readonly_ok = True
            write_json(run, 'READONLY_INPUT_AUDIT.json', {'utc': now(), 'passed': True,
                'protected_file_count': len(protocol['protected_inputs']),
                'statement': 'Recorded weights, original CSV/JSON and all original HDF5 bytes have unchanged SHA256.'})
        except Exception as exc:
            if error is None:
                error = exc
            if not (run/'READONLY_INPUT_AUDIT.json').exists():
                write_json(run, 'READONLY_INPUT_AUDIT.json', {'utc': now(), 'passed': False, 'error': str(exc)})
    if error is not None:
        write_json(run, 'FAILED.json', {'utc': now(), 'error': str(error), 'readonly_audit_passed': readonly_ok,
              'traceback': ''.join(traceback.format_exception(type(error), error, error.__traceback__))})
        raise error
    write_json(run, 'RESULT_FILES.json', [file_record(p) for p in sorted((run/'Full').iterdir()) if p.is_file()]
               + [file_record(run/'READONLY_INPUT_AUDIT.json')])
    write_json(run, 'COMPLETE.json', {'utc': now(), 'models': ['Full'], 'conditions': 13,
                                    'sample_forwards': 10400, 'readonly_audit_passed': readonly_ok,
                                    'result_files_sha256': sha_file(run/'RESULT_FILES.json')})
    print('\n全部推理和只读核对通过。下一步：python -B run_project2.py report', flush=True)


def main():
    parser = argparse.ArgumentParser(description='项目2：冻结Full的地形—影像配准偏差测试')
    parser.add_argument('command', choices=('prepare', 'run', 'report', 'status', 'pack', 'selftest'))
    command = parser.parse_args().command
    if command == 'prepare': prepare()
    elif command == 'run': run_analysis()
    elif command == 'status': prep.status()
    elif command == 'pack': prep.pack()
    elif command == 'selftest':
        from selftest_project2 import main as test_main
        test_main()
    elif command == 'report':
        verify_package(); run, protocol = prep.load_protocol(); valid_design(run); prep.setup_writes()
        if not (run/'COMPLETE.json').is_file() or (run/'FAILED.json').exists():
            raise AnalysisError('只为全部条件与只读审查均通过的run生成报告。')
        from report_project2 import create_report
        create_report(run)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('\n停止：'+str(exc), flush=True)
        print('保留原模型和所有已有结果。排查：python -B run_project2.py status', flush=True)
        sys.exit(1)
