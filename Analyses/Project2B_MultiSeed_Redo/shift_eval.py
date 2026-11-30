# -*- coding: utf-8 -*-
"""Pure frozen inference on either Validation or Test for a paired model run.

All model/training definitions come from the exact copied original paired code.
This file never trains, selects hyperparameters, replaces centers or thresholds.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.utils.data import Dataset
from shift_ops import apply_shift_chw, make_conditions

COND = ('AuxOn_matched', 'AuxOff_matched')


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(p):
    with Path(p).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p, records):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        if records:
            w = csv.DictWriter(f, fieldnames=list(records[0]), extrasaction='ignore')
            w.writeheader()
            w.writerows(records)


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


class ShiftView(Dataset):
    def __init__(self, original_dataset, dy=0, dx=0):
        self.original_dataset = original_dataset
        self.dy = int(dy)
        self.dx = int(dx)

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, index):
        image, mask, label, idx = self.original_dataset[index]
        if self.dy or self.dx:
            shifted = apply_shift_chw(image.detach().cpu().numpy(), (12, 13), self.dy, self.dx)
            image = torch.from_numpy(shifted)
        return image, mask, label, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', required=True, help='Independent paired training package root')
    ap.add_argument('--run', required=True, help='Frozen matched pair run')
    ap.add_argument('--split', choices=('validation', 'test'), required=True)
    ap.add_argument('--output', required=True, help='New output directory, never original run')
    ap.add_argument('--tolerance', type=float, default=1e-5)
    a = ap.parse_args()

    package = Path(a.package).resolve()
    run = Path(a.run).resolve()
    output = Path(a.output).resolve()
    if not package.is_dir() or not run.is_dir():
        raise RuntimeError('Training package or run directory does not exist')
    if output == package or output == run or package in output.parents or run in output.parents:
        raise RuntimeError('New inference output must be entirely separate from the paired training package')
    if output.exists():
        raise RuntimeError('Refusing to overwrite an existing inference directory: ' + str(output))
    if a.tolerance <= 0 or a.tolerance > 1e-5:
        raise RuntimeError('Cannot relax score tolerance beyond the predeclared maximum 1e-5')

    sys.path.insert(0, str(package))
    import reference_core as core
    import paired_experiment as ex
    from paired_utils import load_protocol, check_file_stats

    protocol = load_protocol(package, run)
    ex.verify_environment(protocol)
    if protocol.get('mode') != 'FORMAL_MATCHED_PAIR':
        raise RuntimeError('Only FORMAL_MATCHED_PAIR protocol runs are accepted')
    settings = protocol['settings']
    if int(settings['in_channels']) != 14 or int(settings['img_size']) != 128:
        raise RuntimeError('Unexpected network input definition')
    assert tuple(int(i) % 14 for i in settings['terrain_channel_indices']) == (12, 13)
    if protocol['auxiliary_weights'] != {'AuxOn_matched': 0.2, 'AuxOff_matched': 0.0}:
        raise RuntimeError('Unexpected auxiliary conditions')

    if a.split == 'validation':
        if not (run / 'PAIR_READY_FOR_TEST.json').is_file():
            raise RuntimeError('Both models must be frozen before validation shifts')
        manifest = run / 'validation_manifest.csv'
        saved_predictions = 'VALIDATION_predictions.csv'
        stage = 'final_validation'
        expected_n = int(protocol['expected_counts']['validation'])
        if (run / 'TEST_STARTED.json').exists():
            print('[INFO] Validation re-read after Test was previously started; this does not make Test independent.')
    else:
        if not (run / 'TEST_COMPLETE.json').is_file():
            raise RuntimeError('The original one-time Test evaluation must finish before Test shifts')
        manifest = run / 'test_manifest.csv'
        saved_predictions = 'FINAL_TEST_predictions.csv'
        stage = 'frozen_test'
        expected_n = int(protocol['expected_counts']['test'])
        complete = json.loads((run / 'TEST_COMPLETE.json').read_text(encoding='utf-8-sig'))
        if file_hash(manifest) != complete['test_manifest_sha256']:
            raise RuntimeError('Test manifest hash mismatch')

    records = read_csv(manifest)
    if len(records) != expected_n:
        raise RuntimeError(f'{a.split} expected {expected_n} rows; found {len(records)}')
    check_file_stats(records)
    labels = np.array([int(r['label']) for r in records], dtype=np.int64)
    if len(set(int(v) for v in labels)) != 2:
        raise RuntimeError('Both classes must occur in the evaluation split')
    if a.split == 'test' and (int(labels.sum()) != 71 or int((labels == 0).sum()) != 729):
        raise RuntimeError('Unexpected Test class counts')

    # Read original, content-hash checked samples; same core pipeline, no Test during validation mode.
    ex.apply_settings(protocol)
    store = ex.StrictStore(records, bool(protocol['preload_to_ram']))
    dataset = ex.StrictDataset(records, store, augment=False, normal=False)
    conditions = make_conditions((1, 2, 4))
    if len(conditions) != 13:
        raise RuntimeError('Unexpected shift count')

    tmp_out = output.with_name(output.name + '.incomplete')
    if tmp_out.exists():
        raise RuntimeError('A previous incomplete run exists: ' + str(tmp_out))
    tmp_out.mkdir(parents=True)
    model_results, metrics, baseline_verification, model_integrity = [], [], [], []
    original_inputs = {}
    for model_name in COND:
        frozen = ex.verify_frozen(run, model_name, protocol)
        device = ex.apply_settings(protocol, model_name)
        ex.seed_everything(int(protocol['seed']))
        model = core.DeepSVDD(core.Encoder(), center=None)
        state = ex.load_weights(run / model_name / 'best_deep_svdd.pt')
        original_center_file = ex.load_weights(run / model_name / 'initial_normal_center.pt')
        original_center = (original_center_file['center'] if isinstance(original_center_file, dict)
                           else original_center_file)
        if 'center' not in state or not torch.equal(state['center'].cpu(), original_center.cpu()):
            raise RuntimeError(f'{model_name}: frozen checkpoint center differs from the saved center')
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        model.eval()
        before = ex.tensor_state_sha(model.state_dict())
        threshold = float(frozen['threshold'])
        reference = read_csv(run / model_name / saved_predictions)
        saved_by_name = {r['filename']: r for r in reference}
        if len(saved_by_name) != expected_n or {r['filename'] for r in records} != set(saved_by_name):
            raise RuntimeError(f'{model_name}: saved reference sample IDs do not match')
        if a.split == 'test':
            completed = json.loads((run / 'TEST_COMPLETE.json').read_text(encoding='utf-8-sig'))
            if file_hash(run / model_name / saved_predictions) != completed['prediction_sha256'][model_name]:
                raise RuntimeError(f'{model_name}: original Test predictions hash mismatch')

        original_score = original_pred = None
        for condition in conditions:
            view = ShiftView(dataset, condition['dy'], condition['dx'])
            # Original evaluate uses EpochBatches and deterministic input proof: no train / gradient.
            ev, scores, ys, indices, input_proof = ex.evaluate(model, view, protocol, stage, threshold)
            if not np.array_equal(ys, labels):
                raise RuntimeError(f'{model_name}/{condition["condition"]}: label order differs')
            if not np.array_equal(indices, np.arange(expected_n)):
                raise RuntimeError(f'{model_name}/{condition["condition"]}: input order differs')
            digest_key = condition['condition']
            if digest_key in original_inputs and original_inputs[digest_key] != input_proof['input_sha256']:
                raise RuntimeError(f'{condition["condition"]}: AuxOn/AuxOff input digest mismatch')
            original_inputs[digest_key] = input_proof['input_sha256']
            if condition['offset_px'] == 0:
                max_diff = max(abs(float(saved_by_name[r['filename']]['anomaly_score']) - float(score))
                               for r,score in zip(records,scores))
                mismatched_preds = sum(int(saved_by_name[r['filename']]['pred_label']) != int(score >= threshold)
                                      for r,score in zip(records,scores))
                mismatched_labels = sum(int(saved_by_name[r['filename']]['true_label']) != int(label)
                                       for r,label in zip(records,labels))
                if max_diff > a.tolerance or mismatched_preds or mismatched_labels:
                    raise RuntimeError(f'{model_name}: clean {a.split} failed reproduction gate, '
                                       f'max_diff={max_diff}, preds={mismatched_preds}, labels={mismatched_labels}')
                if a.split == 'test':
                    orig_proof = json.loads((run/model_name/'TEST_input_proof.json').read_text(encoding='utf-8-sig'))
                    if input_proof != orig_proof:
                        raise RuntimeError(f'{model_name}: original Test input proof mismatch')
                original_score = scores.copy()
                original_pred = (scores >= threshold).astype(np.int64)
                baseline_verification.append({'model':model_name,'split':a.split,'n':expected_n,
                    'maximum_score_difference':float(max_diff), 'prediction_mismatches':mismatched_preds,
                    'label_mismatches':mismatched_labels, 'input_sha256':input_proof['input_sha256']})
                print(f'[PASS] {model_name} {a.split} original prediction reproduction: max_delta={max_diff:.3g}',flush=True)
            else:
                assert original_score is not None
                print(f'[INFER] {a.split} {model_name} {condition["condition"]}',flush=True)
            prediction = (scores >= threshold).astype(np.int64)
            for i,r in enumerate(records):
                model_results.append({'model':model_name,'condition':condition['condition'],
                    'offset_px':condition['offset_px'],'direction':condition['direction'],
                    'dy':condition['dy'],'dx':condition['dx'],
                    'filename':r['filename'], 'true_label':int(labels[i]),
                    'mask_positive_ratio':float(r['mask_positive_ratio']),
                    'anomaly_score':float(scores[i]),'frozen_validation_threshold':threshold,
                    'pred_label':int(prediction[i]),'correct':int(prediction[i]==labels[i]),
                    'baseline_anomaly_score':float(original_score[i]),
                    'score_delta_vs_original':float(scores[i]-original_score[i]),
                    'original_pred_label':int(original_pred[i]),
                    'prediction_flip_vs_original':int(prediction[i]!=original_pred[i]),
                    'threshold_source':'Validation'})
            metrics.append({'model':model_name,'condition':condition['condition'],
                'offset_px':condition['offset_px'],'direction':condition['direction'],
                'n':expected_n,**ev,'input_sha256':input_proof['input_sha256']})
        after = ex.tensor_state_sha(model.state_dict())
        if after != before:
            raise RuntimeError(f'{model_name}: model parameter hash changed after inference')
        model_integrity.append({'model':model_name,'state_sha256_before':before,'state_sha256_after':after,
                                'state_unchanged':True,'checkpoint_sha256':file_hash(run/model_name/'best_deep_svdd.pt')})
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    assert len(model_results) == 2 * 13 * expected_n
    write_csv(tmp_out / 'predictions_long.csv',model_results)
    write_csv(tmp_out / 'condition_metrics.csv',metrics)
    write_json(tmp_out / 'reproduction.json',baseline_verification)
    write_json(tmp_out / 'model_integrity.json',model_integrity)
    write_json(tmp_out / 'manifest.json',{
        'completed_utc':datetime.now(timezone.utc).isoformat(),
        'protocol_sha256':file_hash(run/'protocol.json'),
        'source_sha256':protocol['reference_source_sha256'],
        'split':a.split,'seed':int(protocol['seed']),
        'source_run':str(run),'source_package':str(package),
        'original_manifest_sha256':file_hash(manifest),
        'n_images':expected_n,'n_conditions':13,'n_model_conditions':26,
        'input_digests':original_inputs,
        'padding':'reflect', 'terrain_channels_zero_based':[12,13],
        'original_weights_and_thresholds_unchanged':True})
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp_out.rename(output)
    print(f'[PASS] {a.split} shift inference complete: {output}',flush=True)

if __name__ == '__main__':
    main()
