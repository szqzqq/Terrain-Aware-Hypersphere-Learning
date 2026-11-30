"""Chinese HTML and scientific figures for completed, audited project-2 runs."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import html
from pathlib import Path
import numpy as np
from readonly_utils import (AnalysisError, read_csv, read_json, write_text, write_json,
                            out_path, verify_file, now, sha_file)
from registration_ops import DIRECTIONS


def typed(path):
    result = []
    text_fields = {'condition', 'direction', 'group', 'population', 'scope'}
    for r in read_csv(path):
        values = {}
        for k, v in r.items():
            if k in text_fields or v in ('True', 'False'):
                values[k] = v
            elif v == '':
                values[k] = None
            else:
                values[k] = float(v)
        result.append(values)
    return result


def table(rows, columns):
    out = ['<div class="scroll"><table><thead><tr>']
    out += ['<th>'+html.escape(label)+'</th>' for key, label in columns]
    out.append('</tr></thead><tbody>')
    ints = {'n', 'magnitude_px', 'dy', 'dx', 'TP', 'FN', 'TN', 'FP', 'prediction_flips',
            'corrected', 'new_errors', 'event_count', 'both_correct', 'both_wrong'}
    for row in rows:
        out.append('<tr>')
        for k, _ in columns:
            val = row.get(k)
            if val is None:
                text = '—'
            elif k in ints:
                text = str(int(val))
            elif isinstance(val, (float, np.floating)):
                text = f'{val:.4f}'
            else:
                text = str(val)
            out.append('<td>'+html.escape(text)+'</td>')
        out.append('</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def figures(run, overall):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.bbox': 'tight'})
    outputs = []
    for filename, panels in [('ranking_sensitivity', [('ROC_AUC', 'ROC-AUC'), ('AP', 'Average precision')]),
                             ('operating_point_sensitivity', [('recall', 'Recall'), ('specificity', 'Specificity'),
                                                               ('BA', 'Balanced accuracy')])]:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.0*len(panels), 3.8), squeeze=False)
        base = next(r for r in overall if r['condition'] == 'baseline')
        for ax, (metric, label) in zip(axes[0], panels):
            for direction, _, _ in DIRECTIONS:
                selected = sorted([r for r in overall if r['direction'] == direction], key=lambda r: r['magnitude_px'])
                ax.plot([0]+[r['magnitude_px'] for r in selected],
                        [base[metric]]+[r[metric] for r in selected], marker='o', label=direction)
            ax.set_xlabel('Terrain offset (pixels)'); ax.set_ylabel(label)
            ax.set_xticks([0, 1, 2, 4]); ax.set_ylim(0, 1.025); ax.grid(alpha=.2)
        axes[0][-1].legend(title='Content shift', fontsize=9)
        fig.tight_layout()
        for ext in ('png', 'svg'):
            rel = 'figures/'+filename+'.'+ext
            dest = out_path(run, rel); dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise AnalysisError('图已存在；不覆盖已有报告。')
            fig.savefig(dest, dpi=240)
            outputs.append(rel)
        plt.close(fig)
    return outputs


def create_report(run):
    run = Path(run)
    if (run/'REPORT_COMPLETE.json').exists() or (run/'report.html').exists():
        print('已有报告，保留：'+str(run/'report.html')); return
    if not (run/'COMPLETE.json').is_file() or (run/'FAILED.json').exists():
        raise AnalysisError('推理未完整通过，不生成科学结果报告。')
    if sha_file(run/'RESULT_FILES.json') != read_json(run/'COMPLETE.json')['result_files_sha256']:
        raise AnalysisError('结果文件清单哈希不符。')
    for r in read_json(run/'RESULT_FILES.json'):
        verify_file(r)
    audit = read_json(run/'Full'/'model_and_input_audit.json')
    readonly = read_json(run/'READONLY_INPUT_AUDIT.json')
    reproduction = read_json(run/'Full'/'baseline_reproduction.json')
    if not audit['passed'] or not readonly['passed'] or not reproduction['passed']:
        raise AnalysisError('基线或只读审查未通过。')
    overall = typed(run/'Full'/'condition_summary.csv')
    paired = typed(run/'Full'/'paired_error_counts.csv')
    strata = typed(run/'Full'/'coverage_strata.csv')
    ranges = typed(run/'Full'/'direction_ranges.csv')
    generated = figures(run, overall)
    base = overall[0]
    text = f'''# 项目2 地形—影像配准偏差测试

本次使用冻结的原Full模型。原始输入复核通过；权重、全部缓冲量、正常中心和原始输入文件的前后核对通过。
固定阈值为 {base['frozen_validation_threshold']:.16g}。每个条件使用同一800例测试样本。

## 实验实际改变的内容
原预处理完成后，仅在内存副本中将坡度和DEM共同向上、下、左、右平移1、2、4像素。
12个光谱通道、掩膜、影像级标签、预处理规则、模型及阈值保持原值。边界采用reflect填充，不循环回卷、不重新归一化。

## 应怎样解释
ROC-AUC和AP变化反映排序对错位的敏感性；召回率和特异度变化反映原冻结操作点在错位输入上的行为。
先比较各方向在1、2、4像素下相对0像素的变化，再查看哪些覆盖率组发生了漏检或误报。
效果可以不单调，不应只选择最有利的方向。四方向范围是描述性范围，不是置信区间。

## 解释边界
这是人为配准偏差的压力测试，不证明原数据存在相同误差，不是配准校正方法。
主编码器和专用分支都接收被平移的地形通道，因此反映完整模型的地形输入对应关系敏感性，不能只归因于专用分支。
边缘反射填充值也可能影响结果。本实验没有真实背景类型标注，不能支持裸地、河床、道路专属误检结论。
固定阈值结果包含分数分布变化对操作点的影响；不等同于重新校准阈值后的潜在表现。
各方向使用相同样本，不合并为3200个独立样本。不提供多种子、空间独立或新地区泛化证据。
覆盖率是影像块内掩膜比例，不是单体滑坡实际面积。

详细数值见report.html与Full目录下CSV。没有根据测试结果修改任何冻结设置。
'''
    write_text(run, '结果解释_先读我.md', text)
    basic_columns = [('condition', '条件'), ('dy', '上下偏移'), ('dx', '左右偏移'), ('n', '样本数'),
                     ('ROC_AUC', 'ROC-AUC'), ('AP', 'AP'), ('recall', '召回率'),
                     ('specificity', '特异度'), ('BA', 'BA'), ('TP', 'TP'), ('FN', 'FN'),
                     ('TN', 'TN'), ('FP', 'FP'), ('prediction_flips', '相对基线翻转数')]
    delta_columns = [('condition', '条件'), ('delta_ROC_AUC', 'ΔAUC'), ('delta_AP', 'ΔAP'),
                     ('delta_recall', 'Δ召回率'), ('delta_specificity', 'Δ特异度'), ('delta_BA', 'ΔBA'),
                     ('corrected', '原错误改对'), ('new_errors', '原正确变错'),
                     ('mean_abs_delta_score', '平均绝对分数变化')]
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>项目2 地形—影像配准偏差测试</title>',
             '<style>body{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1500px;margin:38px auto;padding:0 24px;color:#203b49;line-height:1.75}h1{font-size:30px}h2{margin-top:36px}p{max-width:1150px}.note{background:#edf4f7;padding:16px;border-left:4px solid #43758c}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;white-space:nowrap;width:100%}td,th{border:1px solid #cbd7dc;padding:8px 11px;text-align:right}th{background:#e7eef2}td:first-child,th:first-child{text-align:left}img{width:100%;height:auto}code{background:#edf1f3;padding:2px 5px}</style>',
             '<body><h1>项目2：地形—影像配准偏差测试</h1>',
             '<p class="note">原Full模型冻结推理；原始800例分数/预测复核通过，参数、中心、缓冲量与输入文件前后核对通过。',
             f'固定Validation阈值：<code>{base["frozen_validation_threshold"]:.16g}</code>。</p>',
             '<p>只平移坡度和DEM；12个光谱通道及掩膜保持不动。固定测试0、1、2、4像素，共13个条件，每个条件800例。正dy向下、正dx向右。边界使用反射填充，预处理后不重新归一化。</p>',
             '<h2>全部条件的检测表现</h2>', table(overall, basic_columns),
             '<h2>相对原始输入的变化</h2>',
             '<p>Δ为错位条件减去原始条件；“改对”和“变错”以同一样本的基线预测为参考。全部比较保留原Validation阈值。</p>',
             table(overall[1:], delta_columns),
             '<h2>排序能力与原操作点的变化</h2>',
             '<img src="figures/ranking_sensitivity.png" alt="各方向AUC与AP随偏移像素变化">',
             '<img src="figures/operating_point_sensitivity.png" alt="各方向召回特异度BA随偏移变化">',
             '<h2>覆盖率分层</h2>',
             '<p>0%及0–5%是本研究定义的正常类，rate为误报率；其余组是滑坡类，rate为召回率。n&lt;30的组只作谨慎的描述。覆盖率不是地表背景类别，也不是单体滑坡面积。</p>',
             table(strata, [('condition', '条件'), ('group', '掩膜覆盖率组'), ('population', '指标'),
                            ('n', '样本数'), ('event_count', '预测阳性数'), ('rate', '比例'),
                            ('delta_rate', '相对基线变化'), ('low_n_warning', '小样本提示')]),
             '<h2>配对错误分布</h2>',
             '<p>该表为描述性配对计数，不将同一样本的多个错位条件当作独立观测，也不提供自动显著性结论。</p>',
             table(paired, [('condition', '条件'), ('group', '样本组'), ('n', '样本数'),
                            ('corrected', '改对'), ('new_errors', '变错'),
                            ('both_correct', '均正确'), ('both_wrong', '均错误'),
                            ('delta_error_rate', '错误率变化')]),
             '<h2>可以支持什么</h2><p>用于报告：冻结模型在给定人为地形偏移下，排序能力、原阈值判别和覆盖率分层错误怎样变化。结论依据全部方向的实际结果，不预先宣称稳健或脆弱。</p>',
             '<h2>解释范围</h2><p>主编码器与专用地形分支都接收移动后的地形通道，不能将结果只归因于专用分支。反射边界也是测试条件的一部分。本实验不测量真实配准精度，不提出校正算法，不证明特定背景误检减少，不提供新地区泛化或地学因果机制证据。</p>',
             '<p>完整逐样本结果位于Full/shift_predictions.csv。direction_ranges.csv记录的四方向范围是描述性范围，不是置信区间。未训练、未重估中心、未选新阈值。</p></body></html>']
    write_text(run, 'report.html', ''.join(parts))
    write_json(run, 'REPORT_COMPLETE.json', {'utc': now(), 'report': 'report.html',
                'figures': generated, 'source_result_files_verified': True,
                'report_sha256': sha_file(run/'report.html')})
    print('报告已生成：'+str(run/'report.html'))
    print('在文件管理器双击report.html；下一步：python -B run_project2.py pack')
