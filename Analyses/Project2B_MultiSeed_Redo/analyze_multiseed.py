# -*- coding: utf-8 -*-
"""CPU-only post-hoc analysis. No torch, training, center update or threshold selection."""
from __future__ import annotations
import argparse
from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score,average_precision_score

ROOT=Path(__file__).resolve().parent
CONDITIONS=['AuxOn_matched','AuxOff_matched']
DISTANCES=[1,2,4]
DIRECTIONS=['up','down','left','right']
METRICS=['ROC_AUC','AP','BA','recall','specificity','accuracy','F1','MCC']

def csv_out(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')

def load_seed(path,seed,split):
    path=Path(path)
    if not (path/'predictions_long.csv').is_file():
        raise FileNotFoundError(f'seed {seed}: no {split} predictions_long.csv at {path}')
    df=pd.read_csv(path/'predictions_long.csv',encoding='utf-8-sig')
    expected={'model','condition','offset_px','direction','filename','true_label','mask_positive_ratio',
              'anomaly_score','frozen_validation_threshold','pred_label','prediction_flip_vs_original'}
    if not expected.issubset(df.columns):
        raise ValueError(f'seed {seed} missing columns: {expected-set(df.columns)}')
    df['seed']=int(seed)
    names=['original']+[f'shift_{d}px_{direction}' for d in DISTANCES for direction in DIRECTIONS]
    n=800 if split=='test' else 245
    if len(df)!=n*len(names)*2:
        raise ValueError(f'seed {seed} expected {n*26} rows, got {len(df)}')
    if set(df.model.unique())!=set(CONDITIONS) or set(df.condition.unique())!=set(names):
        raise ValueError(f'seed {seed}: expected 2 models x 13 exact conditions')
    if not np.isfinite(df.anomaly_score.to_numpy(dtype=float)).all():
        raise ValueError(f'seed {seed}: non-finite scores')
    for (model,cond),g in df.groupby(['model','condition']):
        if len(g)!=n or g.filename.nunique()!=n or g.true_label.nunique()!=2:
            raise ValueError(f'seed {seed}/{model}/{cond}: duplicate/missing samples or single-class labels')
        if g.frozen_validation_threshold.nunique()!=1:
            raise ValueError(f'seed {seed}/{model}/{cond}: threshold not unique')
        t=float(g.frozen_validation_threshold.iloc[0]); score=g.anomaly_score.to_numpy(dtype=float)
        if (np.asarray(g.pred_label,dtype=int)!=(score>=t).astype(int)).any():
            raise ValueError(f'seed {seed}/{model}/{cond}: saved labels do not match threshold')
        if not ((g.offset_px==0).all() if cond=='original' else (g.offset_px>0).all()):
            raise ValueError(f'seed {seed}/{model}/{cond}: inconsistent offset')
    # Every model and every shift must refer to the same set of images and ground-truth masks.
    ref=df[(df.model==CONDITIONS[0]) & (df.condition=='original')][['filename','true_label','mask_positive_ratio']].sort_values('filename').reset_index(drop=True)
    for (_, _),g in df.groupby(['model','condition']):
        x=g[['filename','true_label','mask_positive_ratio']].sort_values('filename').reset_index(drop=True)
        if not ref.equals(x):
            raise ValueError(f'seed {seed}: labels or coverage differ across conditions')
    return df, ref

def scores_metrics(y,s,t):
    pred=(s>=t).astype(int)
    tp=int(((y==1)&(pred==1)).sum())
    tn=int(((y==0)&(pred==0)).sum())
    fn=int(((y==1)&(pred==0)).sum())
    fp=int(((y==0)&(pred==1)).sum())
    recall=tp/(tp+fn)
    spec=tn/(tn+fp)
    precision=tp/(tp+fp) if tp+fp else 0.0
    denom=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return {'ROC_AUC':float(roc_auc_score(y,s)),'AP':float(average_precision_score(y,s)),
            'BA':(recall+spec)/2,'recall':recall,'specificity':spec,
            'accuracy':(tp+tn)/len(y),'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
            'MCC':(tp*tn-fp*fn)/denom if denom else 0.0,
            'TP':tp,'TN':tn,'FP':fp,'FN':fn,'n':len(y)}

def group_metrics(df):
    out=[]
    for (seed,model,cond),g in df.groupby(['seed','model','condition'],sort=False):
        y=g.true_label.to_numpy(dtype=int)
        s=g.anomaly_score.to_numpy(dtype=float)
        t=float(g.frozen_validation_threshold.iloc[0])
        m=scores_metrics(y,s,t)
        m.update(seed=int(seed),model=model,condition=cond,offset_px=int(g.offset_px.iloc[0]),
                 direction=g.direction.iloc[0],threshold=t,
                 flips=int(g.prediction_flip_vs_original.sum()),
                 flip_rate=float(g.prediction_flip_vs_original.mean()))
        out.append(m)
    return pd.DataFrame(out)

def make_seed_results(metrics):
    result=[]
    comparison=[]
    bases={(int(b.seed),b.model):b for _,b in metrics[metrics.offset_px==0].iterrows()}
    seeds=sorted(metrics.seed.unique())
    for seed in seeds:
        seed_dict={}
        for model in CONDITIONS:
            sub=metrics[(metrics.seed==seed)&(metrics.model==model)]
            base=bases[(int(seed),model)]
            for d in DISTANCES:
                seg=sub[sub.offset_px==d]
                if set(seg.direction)!=set(DIRECTIONS) or len(seg)!=4:
                    raise ValueError(f'Missing directions for seed {seed}, {model}, {d}px')
                row={'seed':int(seed),'model':model,'offset_px':d}
                for m in METRICS:
                    row[f'{m}_baseline']=float(base[m])
                    row[f'{m}_shift_avg']=float(seg[m].mean())
                    row[f'{m}_delta']=float(seg[m].mean()-base[m])
                    row[f'{m}_worst_direction']=float(seg[m].min())
                row['flips_total_across_four_directions']=int(seg.flips.sum())
                row['flip_rate_across_four_directions']=float(seg.flip_rate.mean())
                result.append(row)
                seed_dict[(model,d)]=row
        for d in DISTANCES:
            on,off=(seed_dict[(model,d)] for model in CONDITIONS)
            row={'seed':int(seed),'offset_px':d}
            for m in METRICS:
                row[f'{m}_baseline_AuxOn_minus_AuxOff']=on[f'{m}_baseline']-off[f'{m}_baseline']
                row[f'{m}_delta_AuxOn_minus_AuxOff']=on[f'{m}_delta']-off[f'{m}_delta']
                row[f'{m}_shift_AuxOn_minus_AuxOff']=on[f'{m}_shift_avg']-off[f'{m}_shift_avg']
            row['flip_rate_AuxOn_minus_AuxOff']=on['flip_rate_across_four_directions']-off['flip_rate_across_four_directions']
            comparison.append(row)
    return pd.DataFrame(result),pd.DataFrame(comparison)

def summarise_seed_effects(comp):
    result=[]
    selected=['ROC_AUC','AP','BA','recall','specificity']
    for label, table in [('all_observed_seeds',comp),('new_replications_only',comp[comp.seed!=42])]:
        for d in DISTANCES:
            g=table[table.offset_px==d]
            for m in selected:
                c=f'{m}_delta_AuxOn_minus_AuxOff'
                v=g[c].to_numpy(dtype=float)
                if len(v)==0:continue
                result.append({'population':label,'offset_px':d,'metric':m,
                    'n_seeds':len(v),'mean_difference_in_degradation':float(v.mean()),
                    'median_difference_in_degradation':float(np.median(v)),
                    'min_difference':float(v.min()),'max_difference':float(v.max()),
                    'n_AuxOn_degrades_more':int((v<0).sum()),
                    'n_AuxOn_degrades_less':int((v>0).sum()),
                    'n_exact_ties':int((v==0).sum()),
                    'uncertainty_note':'Descriptive across paired seeds, not independent geographic samples.'})
    return pd.DataFrame(result)

def coverage_strata_analysis(df):
    """Evaluate the original fixed 5% image-level label rule without pooling unlike strata.

    Each row is one model/seed/condition/coverage group. Direction averages are
    computed only *within* a coverage stratum, and sample-count warnings stay visible.
    """
    specs = [
        ('normal_FPR','zero_mask',lambda y,r: (y==0)&(r==0)),
        ('normal_FPR','positive_mask_up_to_5pct',lambda y,r: (y==0)&(r>0)&(r<=0.05)),
        ('positive_recall','(5%,10%]',lambda y,r: (y==1)&(r>0.05)&(r<=0.10)),
        ('positive_recall','(10%,20%]',lambda y,r: (y==1)&(r>0.10)&(r<=0.20)),
        ('positive_recall','>20%',lambda y,r: (y==1)&(r>0.20)),
    ]
    rows=[]
    for (seed,model,cond),g in df.groupby(['seed','model','condition'],sort=False):
        labels=g.true_label.to_numpy(dtype=int)
        ratio=g.mask_positive_ratio.to_numpy(dtype=float)
        pred=g.pred_label.to_numpy(dtype=int)
        for population,group,fn in specs:
            select=fn(labels,ratio)
            n=int(select.sum())
            if not n:continue
            positive=int(pred[select].sum())
            rows.append({'seed':int(seed),'model':model,'condition':cond,
                'offset_px':int(g.offset_px.iloc[0]),'direction':str(g.direction.iloc[0]),
                'population':population,'group':group,'n':n,'event_count':positive,
                'rate':positive/n,'low_n_warning':n<30,
                'interpretation':'FPR' if population=='normal_FPR' else 'Recall'})
    strata=pd.DataFrame(rows)
    effects=[]
    for (seed,population,group),group_df in strata.groupby(['seed','population','group'],sort=False):
        block={}
        for model in CONDITIONS:
            x=group_df[group_df.model==model]
            base=x[x.offset_px==0]
            if len(base)!=1:raise ValueError(f'Missing stratum baseline for seed {seed}, {model}, {group}')
            for d in DISTANCES:
                g=x[x.offset_px==d]
                if len(g)!=4 or set(g.direction)!=set(DIRECTIONS):
                    raise ValueError(f'Missing stratum directions for seed {seed}, {model}, {group}, {d}px')
                block[(model,d)]={'baseline':float(base.rate.iloc[0]),'shift_mean':float(g.rate.mean()),
                    'delta':float(g.rate.mean()-base.rate.iloc[0])}
        for d in DISTANCES:
            on,off=block[('AuxOn_matched',d)],block[('AuxOff_matched',d)]
            effects.append({'seed':int(seed),'population':population,'group':group,'offset_px':d,
                'n':int(group_df.n.iloc[0]),'low_n_warning':int(group_df.n.iloc[0])<30,
                'AuxOn_baseline':on['baseline'],'AuxOff_baseline':off['baseline'],
                'AuxOn_shift_mean':on['shift_mean'],'AuxOff_shift_mean':off['shift_mean'],
                'AuxOn_delta':on['delta'],'AuxOff_delta':off['delta'],
                'delta_AuxOn_minus_AuxOff':on['delta']-off['delta']})
    return strata,pd.DataFrame(effects)

def plot_results(comp,results,out,split):
    fig,ax=plt.subplots(figsize=(8.8,5.5))
    for seed,g in comp.groupby('seed'):
        g=g.sort_values('offset_px')
        ax.plot(g.offset_px,g.ROC_AUC_delta_AuxOn_minus_AuxOff,marker='o',
                linestyle='--' if seed==42 else '-',alpha=.65,label=f'seed {int(seed)}'+(' (observed)' if seed==42 else ''))
    ax.axhline(0,color='gray',linestyle=':',linewidth=1)
    ax.set_xticks(DISTANCES)
    ax.set_xlabel('Terrain displacement (pixels)')
    ax.set_ylabel('Difference in ROC-AUC degradation (AuxOn - AuxOff)')
    ax.set_title(f'{split.title()}: Paired robustness effects by random seed')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'{split}_paired_robustness_by_seed.{ext}',dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.8,5.5))
    for m in CONDITIONS:
        sub=results[results.model==m]
        for seed,g in sub.groupby('seed'):
            ax.plot(g.offset_px,g.ROC_AUC_delta,alpha=.17,linewidth=1)
        avg=sub.groupby('offset_px').ROC_AUC_delta.mean().sort_index()
        ax.plot(avg.index,avg.values,marker='o',linewidth=2.5,label=m+' mean across seeds')
    ax.axhline(0,color='gray',linestyle=':',linewidth=1)
    ax.set_xlabel('Terrain displacement (pixels)')
    ax.set_ylabel('Mean ROC-AUC change relative to own unshifted model')
    ax.set_xticks(DISTANCES)
    ax.set_title(f'{split.title()}: Within-model ranking-score degradation')
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'{split}_model_degradation.{ext}',dpi=300)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=('validation','test'),required=True)
    a=ap.parse_args()
    cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    seeds=[42]+list(cfg['seeds_new'])
    dfs=[]; reference=None
    for seed in seeds:
        if seed==42 and a.split=='test':
            path=Path(cfg['historical_seed42_shift_results'])
        else:
            path=ROOT/cfg['output_root']/f'seed_{seed}'/a.split
        df,ref=load_seed(path,seed,a.split)
        if reference is None:reference=ref
        elif not reference.equals(ref):
            raise ValueError('Different sample IDs, labels or mask ratios across seeds; not a matched experiment')
        dfs.append(df)
    df=pd.concat(dfs,ignore_index=True)
    metric=group_metrics(df)
    result,comp=make_seed_results(metric)
    consistency=summarise_seed_effects(comp)
    out=ROOT/cfg['output_root']/f'analysis_{a.split}'
    if out.exists():
        raise RuntimeError(f'Refusing to overwrite existing multi-seed summary: {out}')
    out.mkdir(parents=True,exist_ok=False)
    csv_out(out/'all_seed_condition_metrics.csv',metric)
    csv_out(out/'per_seed_degradation.csv',result)
    csv_out(out/'per_seed_AuxOn_minus_AuxOff.csv',comp)
    csv_out(out/'across_seed_direction_consistency.csv',consistency)
    baseline=metric[metric.offset_px==0].copy()
    csv_out(out/'unshifted_per_seed_metrics.csv',baseline)
    # Total flipped samples are counted once per model+seed, rather than 12 independent samples.
    sample=df[df.condition!='original'].groupby(['seed','model','filename'],as_index=False).agg(
        ever_flip=('prediction_flip_vs_original','max'),n_flips=('prediction_flip_vs_original','sum'))
    flips=sample.groupby(['seed','model'],as_index=False).agg(
        n_samples_ever_flip=('ever_flip','sum'),total_condition_flips=('n_flips','sum'))
    csv_out(out/'flip_summary_per_seed.csv',flips)
    strata,strata_effects=coverage_strata_analysis(df)
    csv_out(out/'coverage_strata_by_seed.csv',strata)
    csv_out(out/'coverage_paired_effects_by_seed.csv',strata_effects)
    plot_results(comp,result,out,a.split)
    with (out/'analysis_manifest.json').open('x',encoding='utf-8') as f:
        json.dump({'split':a.split,'seeds':seeds,'n_models':2,'n_conditions':13,
                   'n_images_per_condition':800 if a.split=='test' else 245,
                   'n_rows':len(df),'primary_robust_metric':'ROC_AUC',
                   'warning':'seed42 is already observed on Test. New runs using this Test are exploratory replication, not a fresh independent test. Repeated shifts are correlated and geographic independence is unverified.',
                   'effect_sign':'Negative (AuxOn change - AuxOff change) means AuxOn loses more metric points than AuxOff.',
                   'no_training_or_threshold_selection':True},f,ensure_ascii=False,indent=2)
    print('[PASS]',a.split,'multi-seed aggregation complete:',out)
    print('[INFO] Number of seeds:',len(seeds),'Images per condition:',800 if a.split=='test' else 245)
    print('[INFO] No Test threshold or hyperparameter selection performed.')

if __name__=='__main__':
    main()
