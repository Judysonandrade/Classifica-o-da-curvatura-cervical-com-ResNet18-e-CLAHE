"""Análises descritivas adicionais calculadas a partir das previsões reservadas."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from .common import CLASS_NAMES, save_json

def load_predictions(out, manifest, mode, seed):
    """Alinha explicitamente IDs e verifica integridade antes de calcular métricas."""
    pred = pd.read_csv(out/f'predictions_{mode}_seed{seed}.csv', dtype={'sample_id': str})
    test = manifest.loc[manifest.split.eq('test'), ['sample_id', 'label']]
    if pred.sample_id.duplicated().any() or set(pred.sample_id) != set(test.sample_id):
        raise ValueError('As previsões não correspondem exatamente ao conjunto de teste.')
    pred = test.merge(pred, on='sample_id', suffixes=('_manifest', ''), validate='one_to_one')
    if not np.array_equal(pred.label_manifest, pred.label):
        raise ValueError('Rótulos divergentes entre previsões e manifesto.')
    probs = pred[[f'p_{k}' for k in range(len(CLASS_NAMES))]].to_numpy()
    if not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise ValueError('Probabilidades inválidas.')
    if not np.array_equal(probs.argmax(1), pred.prediction):
        raise ValueError('A classe prevista não coincide com argmax das probabilidades.')
    return pred

def bootstrap_differences(y, baseline, clahe, count=2000, seed=123):
    """Bootstrap pareado, estratificado pela classe de referência, sem novo ajuste."""
    rng = np.random.default_rng(seed)
    k = len(CLASS_NAMES)
    bins = [np.flatnonzero(y == c) for c in range(k)]
    def score(actual, pred):
        cm = np.bincount(actual*k+pred, minlength=k*k).reshape(k, k)
        denominator = cm.sum(0)+cm.sum(1)
        return np.divide(2*np.diag(cm), denominator, out=np.zeros(k), where=denominator!=0).mean()
    values = np.empty(count)
    for i in range(count):
        ids = np.concatenate([rng.choice(part, len(part), replace=True) for part in bins])
        values[i] = score(y[ids], clahe[ids])-score(y[ids], baseline[ids])
    return values

def analyze(out, manifest, results, bins_count=10):
    primary = results['settings']['seeds'][0]
    frames = {mode: load_predictions(out, manifest, mode, primary) for mode in ['baseline', 'clahe']}
    y = frames['baseline'].label.to_numpy(dtype=int)
    if not np.array_equal(y, frames['clahe'].label):
        raise ValueError('As duas condições não usam o mesmo teste.')
    details = {'primary_seed': primary, 'test_size': len(y), 'modes': {}}
    for mode, frame in frames.items():
        probabilities = frame[[f'p_{k}' for k in range(len(CLASS_NAMES))]].to_numpy()
        confidence = probabilities.max(1)
        correct = frame.prediction.to_numpy() == y
        assignments = np.minimum((confidence*bins_count).astype(int), bins_count-1)
        reliability = []
        for group in range(bins_count):
            ids = assignments == group
            if not ids.any():
                continue
            reliability.append({'lower': group/bins_count, 'upper': (group+1)/bins_count,
                                'count': int(ids.sum()), 'mean_confidence': float(confidence[ids].mean()),
                                'accuracy': float(correct[ids].mean())})
        aucs = [float(roc_auc_score(y==k, probabilities[:, k])) for k in range(len(CLASS_NAMES))]
        aps = [float(average_precision_score(y==k, probabilities[:, k])) for k in range(len(CLASS_NAMES))]
        details['modes'][mode] = {'roc_auc_per_class': aucs, 'roc_auc_macro_ovr': float(np.mean(aucs)),
                                 'average_precision_per_class': aps, 'average_precision_macro': float(np.mean(aps)),
                                 'reliability': reliability,
                                 'ece_top_label': float(sum(v['count']/len(y)*abs(v['mean_confidence']-v['accuracy']) for v in reliability)),
                                 'brier_multiclass_sum': float(np.mean(np.sum((probabilities-np.eye(len(CLASS_NAMES))[y])**2, axis=1)))}
    bootstrap = results['paired_comparison']
    samples = bootstrap_differences(y, frames['baseline'].prediction.to_numpy(),
                                    frames['clahe'].prediction.to_numpy(),
                                    bootstrap['n_bootstrap'], bootstrap['seed'])
    ci = np.quantile(samples, [.025, .975])
    if not np.allclose(ci, bootstrap['ci95'], atol=1e-12):
        raise ValueError('O intervalo reconstruído não corresponde ao resultado salvo.')
    details['bootstrap'] = {'ci95': ci.tolist(), 'replicates': len(samples), 'seed': bootstrap['seed']}
    save_json(out/'additional_analysis.json', details)
    pd.DataFrame({'delta_f1_macro': samples}).to_csv(out/'bootstrap_differences.csv', index=False)
    per_class=[]
    for mode, frame in frames.items():
        run=next(r for r in results['runs'] if r['mode']==mode and r['seed']==primary)
        for k, name in enumerate(CLASS_NAMES):
            report=run['test']['classification_report'][name]
            per_class.append({'mode':mode,'class_name':name,'precision':report['precision'],
                              'recall':report['recall'],'f1':report['f1-score'],'support':int(report['support']),
                              'roc_auc_ovr':details['modes'][mode]['roc_auc_per_class'][k],
                              'average_precision':details['modes'][mode]['average_precision_per_class'][k]})
    pd.DataFrame(per_class).to_csv(out/'metrics_per_class.csv', index=False)
    return details, frames, samples

def extra_plots(plt, fig, out, manifest, results, images, details, frames, samples, save):
    """Produz figuras com definições explícitas e sem seleção de limiares pelo teste."""
    colors = {'baseline':'#245986', 'clahe':'#c67731'}
    labels = {'baseline':'Sem CLAHE', 'clahe':'Com CLAHE'}
    primary=details['primary_seed']
    y=frames['baseline'].label.to_numpy()
    f, axes=plt.subplots(1, 2, figsize=(10, 4.1))
    for ax, (mode, frame) in zip(axes,frames.items()):
        cm=confusion_matrix(y, frame.prediction, labels=range(len(CLASS_NAMES)), normalize='true')
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                ax.text(j,i,f'{100*cm[i,j]:.1f}%',ha='center',va='center',color='white' if cm[i,j]>.5 else '#172f40',fontsize=9)
        ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,
               xlabel='Classe prevista',ylabel='Classe de referência',title=labels[mode])
        plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
    save(f,'matrizes_normalizadas')

    f, ax=plt.subplots(figsize=(8,4))
    x=np.arange(len(CLASS_NAMES))
    for offset,mode in [(-.19,'baseline'),(.19,'clahe')]:
        run=next(r for r in results['runs'] if r['mode']==mode and r['seed']==primary)
        vals=[run['test']['classification_report'][c]['f1-score'] for c in CLASS_NAMES]
        bars=ax.bar(x+offset,vals,.36,color=colors[mode],label=labels[mode])
        ax.bar_label(bars,fmt='%.3f',fontsize=9,padding=3)
    ax.set(xticks=x,xticklabels=CLASS_NAMES,ylabel='F1 por classe',ylim=(0,1))
    ax.legend();save(f,'f1_por_classe')

    f,ax=plt.subplots(figsize=(7,3.8))
    for seed in results['settings']['seeds']:
        vals=[next(r for r in results['runs'] if r['mode']==m and r['seed']==seed)['test']['f1_macro'] for m in labels]
        ax.plot([0,1],vals,marker='o',label=f'Semente {seed}')
    ax.set(xticks=[0,1],xticklabels=list(labels.values()),ylabel='F1 macro no teste',xlim=(-.2,1.2))
    ax.legend();ax.grid(alpha=.15);save(f,'sensibilidade_sementes')

    for curve in ['roc','pr']:
        f,axes=plt.subplots(2,2,figsize=(9.5,6.8))
        for k,ax in enumerate(axes.flat):
            for mode,frame in frames.items():
                p=frame[f'p_{k}'].to_numpy()
                if curve=='roc':
                    a,b,_=roc_curve(y==k,p)
                    value=details['modes'][mode]['roc_auc_per_class'][k]
                    ax.plot(a,b,color=colors[mode],label=f'{labels[mode]}: AUC={value:.3f}')
                else:
                    precision,recall,_=precision_recall_curve(y==k,p)
                    value=details['modes'][mode]['average_precision_per_class'][k]
                    ax.step(recall,precision,where='post',color=colors[mode],label=f'{labels[mode]}: AP={value:.3f}')
            if curve=='roc':
                ax.plot([0,1],[0,1],linestyle='--',color='gray',lw=.8)
                ax.set(xlabel='Taxa de falsos positivos',ylabel='Taxa de verdadeiros positivos')
            else:
                prevalence=float(np.mean(y==k))
                ax.axhline(prevalence,linestyle='--',color='gray',lw=.8,label=f'Prevalência={prevalence:.3f}')
                ax.set(xlabel='Revocação',ylabel='Precisão')
            ax.set(title=CLASS_NAMES[k],xlim=(0,1),ylim=(0,1.02))
            ax.legend(fontsize=8,loc='lower right' if curve=='roc' else 'best');ax.grid(alpha=.15)
        save(f,'curvas_roc' if curve=='roc' else 'curvas_precisao_revocacao')

    f,ax=plt.subplots(figsize=(8,3.8))
    ax.hist(samples,bins=40,color='#4c7d9b',alpha=.9,edgecolor='white')
    ax.axvline(0,color='black',linestyle='--',label='Ausência de diferença')
    for i,v in enumerate(details['bootstrap']['ci95']):
        ax.axvline(v,color='#a75236',linestyle=':',label='Limites percentis de 95%' if i==0 else None)
    ax.set(xlabel='Diferença de F1 macro (com CLAHE - sem CLAHE)',ylabel='Reamostragens')
    ax.legend(fontsize=9);save(f,'bootstrap_diferenca')

    f,ax=plt.subplots(figsize=(6.8,4.1))
    for mode, values in details['modes'].items():
        rel=values['reliability']
        ax.plot([v['mean_confidence'] for v in rel],[v['accuracy'] for v in rel],marker='o',color=colors[mode],label=labels[mode])
    ax.plot([0,1],[0,1],linestyle='--',color='gray',label='Correspondência ideal')
    ax.set(xlabel='Probabilidade máxima média no intervalo',ylabel='Fração de classificações corretas',xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=9);ax.grid(alpha=.15);save(f,'confiabilidade')

    ix=manifest.index[manifest.split.eq('train')][0]
    f,axes=plt.subplots(1,2,figsize=(9,3.6))
    for ax,mode in zip(axes,labels):
        arr=images[mode][ix]
        ax.hist(arr.ravel(),bins=np.arange(257),density=True,color=colors[mode],alpha=.85)
        ax.set(title=labels[mode],xlabel='Intensidade do pixel',ylabel='Frequência relativa',xlim=(0,255))
    save(f,'histogramas_intensidade')
