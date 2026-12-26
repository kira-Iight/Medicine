import clusterbp_lib as lib
import numpy as np
import pandas as pd
from pathlib import Path
out=Path(lib.RESULTS_DIR)/'review'
out.mkdir(exist_ok=True)
w,X,L,P,o=lib.load_cached()
events=pd.read_parquet(Path(lib.DATA_DIR)/'events.parquet')
params=pd.read_csv(Path(lib.RESULTS_DIR)/'clusterbp_params.csv')
rows=[]
audit=[]
ab=[]
for k in range(5):
    train,val,test=lib.fold_masks(w,k)
    cl,dist=lib.assign_phenotypes(P,np.load(Path(lib.MODELS_DIR)/f'templates_fold{k}.npy'))
    lib.set_phenotype_columns(w,cl,dist)
    groups={pid:g.sort_values('cut') for pid,g in w[test].groupby('pid')}
    for t in 'AB':
        print(k,t,flush=True)
        y=w['y_'+t].values
        cols=lib.FEATURE_SETS['full']
        x=lib.load_xgb('full',t,k).predict_proba(w[cols].values)[:,1]
        model,mu,sd,corr=lib.load_gru(t,k)
        g=lib.sigmoid(lib.gru_logits(model,X,L,mu,sd)+corr)
        weight=params.query("target==@t and fold==@k and variant=='ClusterBP_full' and cluster=='global'").w_gru.iloc[0]
        blend=weight*g+(1-weight)*x
        for model_name,score in [('Blend_global_full',blend),('XGB_full',x)]:
            np.testing.assert_allclose(score[test],o[t+'__'+model_name+'__score'].values[test],atol=1e-6)
        cfg=lib.TARGETS[t]
        ev=events[events.code.isin(cfg['codes'])]
        episodes=ev.groupby(['pid',np.floor(ev.td)])['td'].min()
        indices=[]
        for pid,times in episodes.groupby(level=0):
            if pid not in groups:
                continue
            group=groups[pid]
            cuts=group.cut.values
            end=times.values-cfg['gap']
            lo=np.searchsorted(cuts,end-cfg['horizon'],side='right')
            hi=np.searchsorted(cuts,end,side='right')
            for j,(a,b) in enumerate(zip(lo,hi)):
                if b>a:
                    indices.append((group.index.values[a:b],j==0))

        for name,s in [('XGB',x),('Blend',blend),('maxSBP',lib.rule_score(w,t)),('meanSBP',w.sbp_mean.values)]:
            for split in ([False,True] if name in ['XGB','Blend'] else [False]):
                pred=np.zeros(len(y),bool)
                for c in (range(lib.N_CLUSTERS) if split else [-1]):
                    mask=val&(cl==c) if split else val
                    z=s[mask]
                    thr,_=lib.best_threshold(y[mask],z)
                    audit.append([t,k,name,c,thr,z.min(),thr==z.min()])
                    budget=int(len(z)*3/70)
                    threshold=np.partition(z,-budget-1)[-budget-1]
                    pred |= (s>threshold)&((cl==c) if split else True)
                hits=np.array([(f,pred[idx].any()) for idx,f in indices])
                rows.append([t,k,name,split,val.sum(),pred[val].sum(),test.sum(),pred[test].sum(),*[(hits[:,0]==f).sum() for f in [True,False]],*[(hits[hits[:,0]==f,1]).sum() for f in [True,False]]])

        features=w[[c for c in cols if c!='bmi']].values
        m=lib.fit_xgb(features[train],y[train],features[val],y[val],lib.SEED+k)
        xb=m.predict_proba(features)[:,1]
        from sklearn.metrics import average_precision_score
        weight2=lib.tune_blend(y[val],g[val],xb[val])["global"][0]
        ab.extend(zip(np.flatnonzero(test),[t]*test.sum(),xb[test],x[test],blend[test],(weight2*g+(1-weight2)*xb)[test]))
        pd.DataFrame(rows,columns='target fold model separate validation val_alerts windows alerts first repeat detected_first detected_repeat'.split()).to_csv(out/'budget.csv',index=False)
        pd.DataFrame(audit,columns='target fold model cluster threshold minimum equal'.split()).to_csv(out/'audit.csv',index=False)
if ab:
    pd.DataFrame(ab,columns=['idx','target','no_bmi','full','blend','blend_no_bmi']).to_parquet(Path(lib.CACHE_DIR)/'review.parquet')

from sklearn.metrics import average_precision_score, roc_auc_score

scores=pd.read_parquet(Path(lib.CACHE_DIR)/'review.parquet')
metrics=[]
for target,data in scores.groupby('target'):
    labels=w.loc[data.idx,'y_'+target].values
    for col in ['full','no_bmi','blend','blend_no_bmi']:
        metrics.append([target,col,average_precision_score(labels,data[col]),roc_auc_score(labels,data[col])])
pd.DataFrame(metrics,columns=['target','XGB','AUPRC','AUROC']).to_csv(out/'bmi.csv',index=False)
summary=pd.read_csv(out/'budget.csv').groupby(['target','model','separate']).sum().drop(columns='fold')
assert (summary['first']+summary['repeat']==summary.index.get_level_values('target').map({'A':14506,'B':87698})).all()
summary['alerts_week']=summary.alerts*7/(3*summary.windows)
summary['validation_week']=summary.val_alerts*7/(3*summary.validation)
for kind in ['first','repeat']:
    summary['sensitivity_'+kind]=summary['detected_'+kind]/summary[kind]
summary.to_csv(out/'summary.csv')
