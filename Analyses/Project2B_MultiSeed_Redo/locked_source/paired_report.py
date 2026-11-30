"""Offline analysis of the frozen pair. Never fit a threshold from Test."""
from __future__ import annotations
import html
import math
from pathlib import Path
import zipfile
import numpy as np
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
from paired_utils import PairError,read_json,read_csv,write_csv,write_json,write_text,sha_file,load_protocol

CONDITIONS=('AuxOn_matched','AuxOff_matched')

def wilson(events,n):
    if n==0:return None,None
    z=1.959963984540054;p=events/n;denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.,center-half),min(1.,center+half)

def mcnemar_exact(corrected,new_errors):
    n=corrected+new_errors
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(corrected,new_errors)+1))/(2**n))

def html_table(rows,fields):
    head='<tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'
    body=[]
    for row in rows:
        cells=[]
        for field in fields:
            value=row.get(field,'')
            if isinstance(value,float):value=f'{value:.6f}'
            cells.append('<td>'+html.escape(str(value))+'</td>')
        body.append('<tr>'+''.join(cells)+'</tr>')
    return '<div class="table"><table>'+head+''.join(body)+'</table></div>'

def create_report(run):
    run=Path(run).resolve();package=run.parents[1]
    protocol=load_protocol(package,run)
    if not (run/'TEST_COMPLETE.json').is_file():raise PairError('Test 尚未完整结束。')
    completed=read_json(run/'TEST_COMPLETE.json')
    for condition in CONDITIONS:
        if sha_file(run/condition/'FINAL_TEST_predictions.csv')!=completed['prediction_sha256'][condition]:raise PairError('冻结测试预测改变：'+condition)
    data={c:read_csv(run/c/'FINAL_TEST_predictions.csv') for c in CONDITIONS}
    by_name={c:{r['filename']:r for r in rows} for c,rows in data.items()}
    if set(by_name[CONDITIONS[0]])!=set(by_name[CONDITIONS[1]]):raise PairError('两组样本集合不同。')
    for name in by_name[CONDITIONS[0]]:
        a,b=[by_name[c][name] for c in CONDITIONS]
        if a['true_label']!=b['true_label'] or a['mask_positive_ratio']!=b['mask_positive_ratio']:raise PairError('配对标签或覆盖率不一致。')
    summary=read_csv(run/'FINAL_TEST_summary.csv')
    if sha_file(run/'FINAL_TEST_summary.csv')!=completed['summary_sha256']:raise PairError('测试汇总改变。')
    for condition,rows in data.items():
        labels=np.array([int(r['true_label']) for r in rows]);scores=np.array([float(r['anomaly_score']) for r in rows])
        frozen=read_json(run/condition/'FROZEN.json')
        if any(float(r['frozen_validation_threshold'])!=frozen['threshold'] for r in rows):raise PairError('预测阈值与冻结记录不同。')
        if any(int(r['pred_label'])!=int(float(r['anomaly_score'])>=frozen['threshold']) for r in rows):raise PairError('预测与冻结阈值不一致。')
        metric=next(r for r in summary if r['condition']==condition)
        if abs(float(metric['ROC_AUC'])-roc_auc_score(labels,scores))>1e-12 or abs(float(metric['AP'])-average_precision_score(labels,scores))>1e-12:raise PairError('CSV 与汇总的排序指标不一致。')
    cutoff=float(protocol['settings']['landslide_area_ratio_threshold'])
    specs=[('normal_FPR','zero_mask',lambda y,r:y==0 and r==0),
           ('normal_FPR','positive_mask_up_to_5pct',lambda y,r:y==0 and 0<r<=cutoff),
           ('positive_recall','(5%,10%]',lambda y,r:y==1 and cutoff<r<=.10),
           ('positive_recall','(10%,20%]',lambda y,r:y==1 and .10<r<=.20),
           ('positive_recall','(20%,100%]',lambda y,r:y==1 and .20<r<=1.)]
    strata=[];paired=[]
    for population,group,predicate in specs:
        for condition,rows in data.items():
            selected=[r for r in rows if predicate(int(r['true_label']),float(r['mask_positive_ratio']))]
            n=len(selected);events=sum(int(r['pred_label']) for r in selected)
            low,high=wilson(events,n)
            strata.append(dict(condition=condition,population=population,group=group,n=n,event_count=events,
                               rate=events/n if n else None,ci95_low=low,ci95_high=high,low_n_warning=n<30,
                               interval_scope='Wilson patch-level descriptive; spatial independence unverified'))
    for population,group,predicate in [('overall_error','all',lambda y,r:True),*specs]:
        corrected=new_errors=both_correct=both_wrong=0
        for name in by_name[CONDITIONS[0]]:
            a,b=[by_name[c][name] for c in CONDITIONS]
            if not predicate(int(a['true_label']),float(a['mask_positive_ratio'])):continue
            ac=int(a['pred_label'])==int(a['true_label']);bc=int(b['pred_label'])==int(b['true_label'])
            corrected+=int(ac and not bc);new_errors+=int(bc and not ac)
            both_correct+=int(ac and bc);both_wrong+=int(not ac and not bc)
        n=corrected+new_errors+both_correct+both_wrong
        paired.append(dict(candidate='AuxOn_matched',reference='AuxOff_matched',population=population,group=group,n=n,
                           corrected=corrected,new_errors=new_errors,both_correct=both_correct,both_wrong=both_wrong,
                           delta_error_rate=(new_errors-corrected)/n if n else None,
                           mcnemar_exact_p_unadjusted=mcnemar_exact(corrected,new_errors),low_n_warning=n<30))
    on,off=[next(r for r in summary if r['condition']==c) for c in CONDITIONS]
    differences=[dict(metric=k,AuxOn=float(on[k]),AuxOff=float(off[k]),delta_AuxOn_minus_AuxOff=float(on[k])-float(off[k]))
                 for k in ('ROC_AUC','AP','BA','recall','specificity','accuracy','precision','F1','MCC')]
    write_csv(run,'analysis/coverage_strata.csv',strata,replace=True)
    write_csv(run,'analysis/paired_errors.csv',paired,replace=True)
    write_csv(run,'analysis/metric_differences.csv',differences,replace=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#355F77','#AC8C69']
    fig,axes=plt.subplots(1,2,figsize=(10,4.3))
    for condition,color in zip(CONDITIONS,colors):
        rows=data[condition];y=np.array([int(r['true_label']) for r in rows]);s=np.array([float(r['anomaly_score']) for r in rows])
        fpr,tpr,_=roc_curve(y,s);p,r,_=precision_recall_curve(y,s)
        axes[0].plot(fpr,tpr,label=condition,color=color);axes[1].plot(r,p,label=condition,color=color)
    axes[0].plot([0,1],[0,1],color='#B0B0B0',linestyle='--',linewidth=1)
    axes[0].set(xlabel='False positive rate',ylabel='Recall',title='Frozen Test ROC')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Frozen Test precision–recall')
    for ax in axes:ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.tight_layout()
    for suffix in ('png','svg'):fig.savefig(run/'analysis'/('ROC_PR.'+suffix),dpi=300,bbox_inches='tight')
    plt.close(fig)
    fields=['condition','ROC_AUC','AP','BA','recall','specificity','TP','FN','TN','FP','threshold']
    warning='本组仅一个随机种子。覆盖率是影像块内滑坡掩膜比例，不能解释为地表背景类别或单个滑坡实际面积。配对检验为探索性的未校正 p 值；未验证空间独立性。'
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>辅助地形监督成对实验</title>
<style>body{font:16px/1.65 Arial,"Microsoft YaHei",sans-serif;max-width:1250px;margin:32px auto;padding:0 22px;color:#20343e}table{border-collapse:collapse;min-width:750px;width:100%;font-size:14px}th,td{border:1px solid #d6dfe3;padding:9px;text-align:left}th{background:#e6edf1}.table{overflow:auto;margin-bottom:22px}img{max-width:100%}</style>'''
    text+='<h1>辅助地形监督开启与关闭：成对实验结果</h1>'
    text+='<p>两组的模型结构、初始参数、数据和共同训练轮次输入已通过配对核验，仅地形 BCE 系数为 0.2 与 0.0。正常中心由各自预训练编码器分别计算。此处为新实验，不能自动替代历史 Full 记录。</p>'
    text+='<p>'+html.escape(warning)+'</p><h2>整体表现</h2>'+html_table(summary,fields)
    text+='<h2>指标差：开启减关闭</h2>'+html_table(differences,['metric','AuxOn','AuxOff','delta_AuxOn_minus_AuxOff'])
    text+='<p>差值正负应结合指标解释；不预设辅助监督必须改善所有指标，不按 Test 结果重新选择配置。</p><img src="ROC_PR.png" alt="ROC and precision–recall curves">'
    text+='<h2>掩膜覆盖率分层</h2>'+html_table(strata,['condition','population','group','n','event_count','rate','ci95_low','ci95_high','low_n_warning'])
    text+='<h2>配对错误变化</h2><p>corrected：关闭时错误、开启后正确；new_errors：关闭时正确、开启后错误。delta_error_rate 为开启减关闭，负值表示错误率降低。</p>'
    text+=html_table(paired,['population','group','n','corrected','new_errors','delta_error_rate','mcnemar_exact_p_unadjusted'])
    text+='<h2>解释范围</h2><p>两组保留同样的掩膜加权重建，因此关闭辅助地形监督不等于完全移除像素掩膜信息。AE 根据各自目标的正常验证损失选模，最佳轮次可不同；本对照评估该监督配置在既定选择规则下的作用。它不能单独证明专用分支优于直接输入地形，也不能证明论文新颖性或跨地区泛化。</p></html>'
    write_text(run,'analysis/report.html',text,replace=True)
    write_json(run,'analysis/interpretation_limits.json',{'warnings':[warning,*protocol['limitations']]},replace=True)
    archive=run/'发回_成对实验结果.zip'
    # New analysis archive contains evidence only: no HDF5 or model weights.
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(run.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.csv','.json','.txt','.html','.png','.svg'):
                z.write(path,path.relative_to(run).as_posix())
        for name in protocol['package_hashes']:
            z.write(package/name,'code_snapshot/'+name)
    print('报告：'+str(run/'analysis/report.html'),flush=True)
    print('请发回：'+str(archive),flush=True)
    return archive
