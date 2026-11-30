"""Pure array shifts and paired summaries; never opens model or HDF5 files."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import numpy as np
from readonly_utils import AnalysisError, GROUPS, coverage_group

MAGNITUDES = (1, 2, 4)
DIRECTIONS = (('up', -1, 0), ('down', 1, 0), ('left', 0, -1), ('right', 0, 1))
TERRAIN_CHANNELS = (12, 13)  # zero-based: slope and DEM


def conditions():
    result = [{'condition': 'baseline', 'magnitude_px': 0, 'direction': 'none', 'dy': 0, 'dx': 0}]
    for k in MAGNITUDES:
        for name, dy, dx in DIRECTIONS:
            result.append({'condition': f'shift_{k}px_{name}', 'magnitude_px': k,
                           'direction': name, 'dy': dy*k, 'dx': dx*k})
    return result


def design():
    return {'project': 2, 'version': '1.0', 'model': 'Full', 'conditions': conditions(),
            'positive_dy': 'down', 'positive_dx': 'right',
            'terrain_channels_zero_based': list(TERRAIN_CHANNELS),
            'optical_channels_zero_based': list(range(12)),
            'shift_stage': 'after unchanged original resize and per-band normalization; no renormalization',
            'border': 'numpy reflect; no periodic wrap; no cropping or test-sample exclusion',
            'label_and_mask': 'unchanged', 'frozen_items': ['weights', 'all buffers', 'center', 'Validation threshold'],
            'expected_n_per_condition': 800, 'condition_count': 13,
            'sample_forwards': 10400, 'interpretation': 'synthetic input-correspondence sensitivity only'}


def shift_terrain(batch, dy, dx):
    """Return a fresh BCHW copy. Positive dy/dx moves terrain content down/right."""
    x = np.asarray(batch)
    if x.ndim != 4 or x.shape[1] != 14 or x.shape[0] < 1 or min(x.shape[2:]) < 2:
        raise AnalysisError('错位输入必须为非空 B×14×H×W 数组。')
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise AnalysisError('错位输入必须为有限浮点数组。')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (dy, dx)):
        raise AnalysisError('平移量必须为整数像素。')
    allowed = {(c['dy'], c['dx']) for c in conditions()}
    if (dy, dx) not in allowed:
        raise AnalysisError('仅允许固定的 0 或四方向 1、2、4 像素平移，不选择新偏移。')
    h, w = x.shape[2:]
    if abs(dy) >= h or abs(dx) >= w:
        raise AnalysisError('平移量不能达到或超过影像尺寸。')
    out = x.copy()
    if dy == dx == 0:
        return out
    py, px = abs(dy), abs(dx)
    terrain = x[:, 12:14, :, :]
    padded = np.pad(terrain, ((0, 0), (0, 0), (py, py), (px, px)), mode='reflect')
    y0, x0 = py-dy, px-dx
    out[:, 12:14] = padded[:, :, y0:y0+h, x0:x0+w]
    if not np.array_equal(out[:, :12], x[:, :12]):
        raise AnalysisError('光谱通道发生改变，停止。')
    return out


def validated_scores(y, scores, threshold):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or scores.shape != y.shape or len(y) == 0:
        raise AnalysisError('标签与分数的长度或维度不符。')
    if not np.isfinite(scores).all() or not np.isfinite(threshold) or not np.isin(y, [0, 1]).all():
        raise AnalysisError('标签、分数或冻结阈值无效。')
    return y.astype(np.int64), scores


def metrics(y, scores, threshold):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y, scores = validated_scores(y, scores, threshold)
    p = scores >= threshold
    tp = int(((y == 1) & p).sum()); fn = int(((y == 1) & ~p).sum())
    tn = int(((y == 0) & ~p).sum()); fp = int(((y == 0) & p).sum())
    if not tp+fn or not tn+fp:
        raise AnalysisError('整体指标需要同时有正常类和滑坡类。')
    recall = tp/(tp+fn); specificity = tn/(tn+fp)
    return {'n': len(y), 'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
            'ROC_AUC': float(roc_auc_score(y, scores)),
            'AP': float(average_precision_score(y, scores)),
            'recall': recall, 'specificity': specificity, 'BA': (recall+specificity)/2,
            'FPR': 1-specificity, 'precision': tp/(tp+fp) if tp+fp else 0.0,
            'accuracy': (tp+tn)/len(y), 'frozen_validation_threshold': float(threshold)}


def paired_counts(y, baseline, shifted, threshold):
    y, baseline = validated_scores(y, baseline, threshold)
    _, shifted = validated_scores(y, shifted, threshold)
    old = (baseline >= threshold).astype(np.int64)
    new = (shifted >= threshold).astype(np.int64)
    old_error = old != y; new_error = new != y
    corrected = int((old_error & ~new_error).sum())
    added = int((~old_error & new_error).sum())
    return {'n': len(y), 'prediction_flips': int((old != new).sum()),
            'corrected': corrected, 'new_errors': added,
            'both_correct': int((~old_error & ~new_error).sum()),
            'both_wrong': int((old_error & new_error).sum()),
            'baseline_errors': int(old_error.sum()), 'shifted_errors': int(new_error.sum()),
            'delta_error_rate': (added-corrected)/len(y)}


def summarize(rows, score_map, threshold):
    expected = [c['condition'] for c in conditions()]
    if set(score_map) != set(expected):
        raise AnalysisError('结果必须完整包含原始条件及全部12种错位条件。')
    y = np.asarray([int(r['true_label']) for r in rows])
    groups = np.asarray([coverage_group(float(r['mask_positive_ratio'])) for r in rows])
    base = np.asarray(score_map['baseline'], dtype=np.float64)
    bm = metrics(y, base, threshold)
    overall, paired, strata = [], [], []
    for condition in conditions():
        key = condition['condition']; scores = np.asarray(score_map[key], dtype=np.float64)
        result = dict(condition); result.update(metrics(y, scores, threshold))
        for name in ('ROC_AUC', 'AP', 'recall', 'specificity', 'BA', 'FPR', 'precision', 'accuracy'):
            result['delta_'+name] = result[name]-bm[name]
        result.update({'median_delta_score': float(np.median(scores-base)),
                       'mean_abs_delta_score': float(np.abs(scores-base).mean()),
                       'max_abs_delta_score': float(np.abs(scores-base).max())})
        result.update(paired_counts(y, base, scores, threshold))
        overall.append(result)
        if key != 'baseline':
            subsets = [('all_samples', np.ones(len(y), dtype=bool)),
                       ('task_normal_all', y == 0), ('task_positive_all', y == 1)]
            subsets += [(g, groups == g) for g in GROUPS]
            for group, mask in subsets:
                if not mask.any():
                    continue
                record = dict(condition, group=group, low_n_warning=int(mask.sum()) < 30)
                record.update(paired_counts(y[mask], base[mask], scores[mask], threshold))
                paired.append(record)
        pred = scores >= threshold
        for group in GROUPS:
            mask = groups == group; n = int(mask.sum())
            normal = group in GROUPS[:2]
            count = int((pred & mask).sum())
            base_count = int(((base >= threshold) & mask).sum())
            strata.append(dict(condition, group=group, n=n,
                               population='normal_FPR' if normal else 'positive_recall',
                               event_count=count, rate=count/n if n else None,
                               baseline_rate=base_count/n if n else None,
                               delta_rate=(count-base_count)/n if n else None,
                               low_n_warning=n < 30))
    return overall, paired, strata


def direction_ranges(overall):
    """Four directions are repeated stress conditions, not independent samples."""
    result = []
    for k in MAGNITUDES:
        selected = [r for r in overall if r['magnitude_px'] == k]
        if len(selected) != 4:
            raise AnalysisError('四方向结果不完整。')
        row = {'magnitude_px': k, 'direction_count': 4, 'n_per_direction': selected[0]['n'],
               'scope': 'descriptive min/max across directions; not a confidence interval'}
        for name in ('ROC_AUC', 'AP', 'BA', 'recall', 'specificity', 'prediction_flips'):
            values = [r[name] for r in selected]
            row[name+'_min'] = min(values); row[name+'_max'] = max(values)
            row[name+'_direction_mean'] = float(np.mean(values))
        result.append(row)
    return result
