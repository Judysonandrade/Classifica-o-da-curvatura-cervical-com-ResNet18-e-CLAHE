"""Relatório acadêmico reproduzível a partir de resultados experimentais verificados."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT, CLASS_NAMES, save_json
from .config import parse_arguments
from .analysis import analyze, extra_plots

NAMES={'baseline':'Sem CLAHE','clahe':'Com CLAHE'}
COLORS=['#285f8f','#c67731','#438977','#945c87']

def number(value,places=4):
    return f'{value:.{places}f}'.replace('.',',')

def percent(value):
    return number(100*value,2)+'%'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed-dir',type=Path,default=ROOT/'data/processed')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'docs')
    parser.add_argument('--dpi',type=int,default=220)
    args,config=parse_arguments(parser,'report')
    if args.dpi<100:raise ValueError('Use pelo menos 100 dpi.')
    out,doc=args.output_dir,args.report_dir
    fig=doc/'figures';fig.mkdir(parents=True,exist_ok=True)
    audit=json.loads((args.processed_dir/'audit.json').read_text(encoding='utf-8'))
    results=json.loads((out/'results.json').read_text(encoding='utf-8'))
    frame=pd.read_csv(args.processed_dir/'manifest.csv',dtype={'sample_id':str})
    primary=results['settings']['seeds'][0]
    selected=results['selected_by_validation']['mode']
    run=next(r for r in results['runs'] if r['mode']==selected and r['seed']==primary)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.dpi':110,'savefig.dpi':args.dpi,'pdf.fonttype':42,'axes.titlesize':11,'legend.fontsize':9})
    def save(figure,stem):
        figure.tight_layout(pad=1.2)
        figure.savefig(fig/f'{stem}.png',dpi=args.dpi,bbox_inches='tight')
        figure.savefig(fig/f'{stem}.pdf',bbox_inches='tight')
        plt.close(figure)
    summary=[]
    for mode in NAMES:
        rr=[r for r in results['runs'] if r['mode']==mode]
        vals=[r['test']['f1_macro'] for r in rr]
        summary.append({'mode':mode,'tratamento':NAMES[mode],'f1_macro_media':float(np.mean(vals)),
                        'f1_macro_dp':float(np.std(vals,ddof=1)) if len(rr)>1 else 0.,
                        'acuracia_media':float(np.mean([r['test']['accuracy'] for r in rr])),
                        'acuracia_balanceada_media':float(np.mean([r['test']['balanced_accuracy'] for r in rr]))})
    pd.DataFrame(summary).to_csv(out/'comparison.csv',index=False)
    details,predictions,samples=analyze(out,frame,results)
    images={m:np.load(args.processed_dir/f'images_{m}.npy',mmap_mode='r') for m in NAMES}
    counts=pd.crosstab(frame.class_name,frame.split).reindex(CLASS_NAMES)[['train','val','test']]
    f,ax=plt.subplots(figsize=(8,3.8))
    counts.plot.bar(stacked=True,color=['#285f8f','#73a697','#ddaa70'],rot=0,ax=ax)
    ax.set(xlabel='',ylabel='Número de radiografias');ax.legend(['Treino','Validação','Teste']);save(f,'distribuicao')
    f,axes=plt.subplots(2,4,figsize=(8,5.3))
    for k,name in enumerate(CLASS_NAMES):
        ix=frame.index[(frame.label==k)&frame.split.eq('train')][0]
        for row,mode in enumerate(NAMES):
            axes[row,k].imshow(images[mode][ix],cmap='gray',vmin=0,vmax=255)
            axes[row,k].axis('off');axes[row,k].set_title(f'{name}\n{NAMES[mode]}',fontsize=9)
    save(f,'preprocessamento')
    f,axes=plt.subplots(1,2,figsize=(9.5,4))
    for ax,mode in zip(axes,NAMES):
        rr=next(r for r in results['runs'] if r['mode']==mode and r['seed']==primary)
        cm=np.asarray(rr['test']['confusion_matrix']);ax.imshow(cm,cmap='Blues')
        for i in range(4):
            for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=9,color='white' if cm[i,j]>.55*cm.max() else '#183147')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,xlabel='Classe prevista',ylabel='Classe de referência',title=NAMES[mode])
        plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
    save(f,'matrizes_confusao')
    f,axes=plt.subplots(1,2,figsize=(9.5,3.6))
    for mode,color in zip(NAMES,COLORS):
        hist=pd.read_json(out/f'history_{mode}_seed{primary}.json')
        axes[0].plot(hist.epoch,hist.train_loss,label=f'{NAMES[mode]}: treino',color=color)
        axes[0].plot(hist.epoch,hist.val_loss,label=f'{NAMES[mode]}: validação',color=color,linestyle='--')
        axes[1].plot(hist.epoch,hist.val_f1_macro,label=NAMES[mode],color=color)
    axes[0].set(xlabel='Época',ylabel='Entropia cruzada ponderada')
    axes[1].set(xlabel='Época',ylabel='F1 macro de validação',ylim=(0,1))
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.15)
    save(f,'curvas_aprendizado')
    f,ax=plt.subplots(figsize=(7,3.7))
    bars=ax.bar([s['tratamento'] for s in summary],[s['f1_macro_media'] for s in summary],yerr=[s['f1_macro_dp'] for s in summary],color=COLORS[:2],capsize=5)
    ax.bar_label(bars,fmt='%.4f',padding=9,fontsize=10)
    ax.axhline(results['majority_baseline']['f1_macro'],color='gray',linestyle='--',label='Classe majoritária')
    ax.set(ylabel='F1 macro no teste',ylim=(0,1));ax.legend();save(f,'comparacao')
    pf=predictions[selected]
    chosen=pd.concat([pf.query('label == prediction').head(4),pf.query('label != prediction').head(4)])
    f,axes=plt.subplots(2,4,figsize=(8,5.5))
    for ax in axes.flat:ax.axis('off')
    for ax,row in zip(axes.flat,chosen.itertuples()):
        ix=frame.index[frame.sample_id==row.sample_id][0]
        ax.imshow(images[selected][ix],cmap='gray',vmin=0,vmax=255)
        ax.set_title(f'Ref.: {CLASS_NAMES[row.label]}\nPred.: {CLASS_NAMES[row.prediction]}',fontsize=8,color='#286c59' if row.label==row.prediction else '#a64d40')
    save(f,'acertos_erros')
    extra_plots(plt,fig,out,frame,results,images,details,predictions,samples,save)
    blocks=build_text(frame,audit,results,summary,details,run,counts)
    content=config['report'].copy();content['blocks']=blocks
    save_json(doc/'report_content.json',content)
    write_markdown(doc,content)
    save_json(out/'report_verification.json',{'test_images':details['test_size'],'prediction_ids_verified':True,
              'probability_rows_verified':True,'bootstrap_ci_reconstructed':True,'figures':sum(b['type']=='figure' for b in blocks)})
    print(f'Relatório acadêmico e {sum(b["type"]=="figure" for b in blocks)} figuras gerados em {doc}',flush=True)

def build_text(frame,audit,res,summary,extra,selected_run,counts):
    blocks=[]
    def h(text,level=1):blocks.append({'type':'heading','text':text,'level':level})
    def p(text):blocks.append({'type':'paragraph','text':text})
    def figure(stem,caption,height=8):blocks.append({'type':'figure','file':f'figures/{stem}.png','caption':caption,'height_cm':height})
    def table(rows,caption):blocks.append({'type':'table','rows':rows,'caption':caption})
    def eq(latex,text):blocks.append({'type':'equation','latex':latex,'text':text})
    n=len(frame);primary=res['settings']['seeds'][0];chosen=res['selected_by_validation']['mode']
    seeds=res['settings']['seeds'];folds=audit.get('folds',7);split_seed=audit.get('split_seed',42)
    pp=audit.get('preprocessing',{'clahe_clip':2.0,'clahe_grid':8});boot=res['paired_comparison']
    met=selected_run['test'];delta=res['paired_comparison']['delta_f1_macro_clahe_minus_baseline'];lo,hi=res['paired_comparison']['ci95']
    comparison='O intervalo inclui zero, de modo que não se estabelece benefício consistente de CLAHE neste conjunto de teste.' if lo<=0<=hi else ('O intervalo favorece CLAHE neste conjunto de teste.' if lo>0 else 'O intervalo favorece a condição sem CLAHE neste conjunto de teste.')
    sizes=frame.split.value_counts()
    h('Resumo',0)
    p(f'Este estudo avalia o efeito do realce local de contraste na classificação de curvaturas cervicais em radiografias do conjunto CSXA V3.0. Após auditoria de correspondência entre imagens e metadados, foram incluídos {n} exames, distribuídos em quatro categorias. Compararam-se imagens sem CLAHE e imagens com CLAHE, mantendo a mesma divisão de dados, uma ResNet18 pré-treinada e congelada e uma camada linear supervisionada. O F1 macro médio no teste foi {number(summary[0]["f1_macro_media"])} ± {number(summary[0]["f1_macro_dp"])} sem CLAHE e {number(summary[1]["f1_macro_media"])} ± {number(summary[1]["f1_macro_dp"])} com CLAHE. Na semente primária, a diferença de F1 macro foi {number(delta)}, com intervalo de 95% [{number(lo)}; {number(hi)}]. {comparison} A análise inclui desempenho por classe, curvas de discriminação e diagnóstico descritivo das probabilidades. A ausência de identificação de pacientes e de validação externa restringe a generalização dos achados.')
    p('Palavras-chave: classificação de imagens; radiografia cervical; transferência de aprendizado; ResNet18; CLAHE.')
    h('Introdução e objetivos')
    p('O alinhamento cervical pode ser caracterizado a partir de relações geométricas observadas em radiografias laterais. O CSXA disponibiliza imagens, pontos anatômicos e categorias de curvatura, possibilitando investigar métodos supervisionados de análise de imagens [1, 2]. Variações de contraste, sobreposição de estruturas e diferenças de enquadramento tornam a tarefa visual desafiadora. O pré-processamento pode modificar a informação acessível ao classificador, mas uma imagem visualmente mais contrastada não implica, necessariamente, melhor desempenho preditivo.')
    p('O objetivo geral é avaliar se o uso de CLAHE melhora a classificação de quatro categorias de curvatura cervical com representações da ResNet18. Os objetivos específicos são verificar a integridade dos pares imagem-rótulo, estabelecer uma comparação controlada, quantificar o desempenho global e por classe e analisar a incerteza da diferença entre condições. A hipótese experimental é que a modificação do contraste possa alterar a separabilidade das representações. A avaliação busca estimar esse efeito no protocolo definido, sem assumir sua direção.')
    h('Fundamentação e delimitação',2)
    p('Redes residuais utilizam conexões de atalho para facilitar a otimização de arquiteturas profundas [3]. A transferência de aprendizado permite reutilizar representações previamente aprendidas e ajustar um classificador ao problema de interesse. Neste estudo, a ResNet18 atua exclusivamente como extratora congelada, enquanto uma camada linear aprende a associação com os rótulos cervicais. O treinamento supervisionado não atualiza toda a rede.')
    p('CLAHE realiza equalização adaptativa de histogramas com limitação de contraste, operando em regiões locais e interpolando seus resultados [4]. O procedimento pode evidenciar estruturas, mas também modificar ruído e texturas. A tarefa investigada é classificação da curvatura em quatro grupos. Ela não equivale à identificação de doença nem à estimação dos pontos anatômicos disponíveis na base.')
    h('Base de dados e auditoria')
    p('O CSXA V3.0, descrito por Ran et al. [1], contém radiografias PNG e anotações JSON com 23 pontos anatômicos, além de metadados em planilha [2]. O arquivo de imagens utilizado corresponde à versão pública verificada por SHA-256; a planilha foi obtida do espelho identificado em [8]. A proveniência e os hashes estão documentados no material suplementar. Apenas os pixels das radiografias constituem a entrada do modelo: idade, sexo, medidas geométricas e pontos anotados não são atributos preditores.')
    p(f'A planilha contém {audit["spreadsheet_records"]} registros e o ZIP contém {audit["zip_images"]} imagens. Foram identificados {len(audit["spreadsheet_numbers_without_image"])} números sequenciais sem arquivo correspondente e duas divergências adicionais na idade codificada nos nomes: 0873166.png versus 0873165 na planilha, e 3556142.png versus 3556143. Os dois pares divergentes foram excluídos, sem correção por inferência. A amostra final compreende {n} pares com correspondência exata entre número, sexo e idade. Esse controle identifica registros, mas não estabelece uma identidade de paciente.')
    p('Os rótulos originais 1, 2 e 5 foram associados a Lordótica, Retificada e Cifótica, respectivamente. Os rótulos 3 e 4, correspondentes aos dois subtipos sigmoides, foram reunidos na classe Sigmoide. A agregação foi definida antes da avaliação e segue os quatro grupos principais apresentados pelos autores [1]. A primeira aba da planilha foi adotada como fonte dos rótulos.')
    rows=[['Classe','Treino','Validação','Teste','Total']]+[[name,str(int(v.train)),str(int(v.val)),str(int(v.test)),str(int(v.sum()))] for name,v in counts.iterrows()]
    rows.append(['Total',str(int(sizes['train'])),str(int(sizes['val'])),str(int(sizes['test'])),str(n)])
    table(rows,'Distribuição das classes após a auditoria e a divisão dos dados.')
    figure('distribuicao','Composição dos conjuntos de treino, validação e teste por classe.',7)
    h('Metodologia experimental')
    h('Divisão e controle de informação',2)
    p(f'A divisão utilizou StratifiedGroupKFold com {folds} partes e semente {split_seed}: {folds-2} partes para treino ({sizes["train"]} imagens), uma para validação ({sizes["val"]}) e uma para teste ({sizes["test"]}). Grupos foram definidos pelo hash dos pixels originais, impedindo que cópias exatas fossem alocadas em conjuntos distintos. A auditoria detectou {audit["exact_duplicate_excess"]} cópias excedentes. Na ausência de identificadores de paciente, permanece possível que imagens não idênticas de um mesmo indivíduo estejam em conjuntos diferentes. Os mesmos conjuntos foram utilizados nas duas condições de contraste.')
    p('O F1 macro de validação determinou a época selecionada e, na semente primária predefinida, a escolha do tratamento para inferência. O teste foi reservado para mensuração do desempenho. As análises adicionais de ROC, precisão-revocação e confiabilidade foram calculadas após o treinamento a partir das previsões salvas, sem ajuste de modelos, limiares ou hiperparâmetros pelo teste.')
    h('Pré-processamento',2)
    p(f'As imagens foram convertidas para tons de cinza de 8 bits. Na condição sem CLAHE, preservaram-se as intensidades antes do redimensionamento. Na condição com CLAHE, empregaram-se clipLimit={number(pp["clahe_clip"],1)} e tileGridSize=({pp["clahe_grid"]},{pp["clahe_grid"]}), aplicados no campo original. O maior lado foi redimensionado para {audit["size"]} pixels e a proporção foi preservada por preenchimento preto. A entrada final possui {audit["size"]} × {audit["size"]} pixels; a imagem foi replicada em três canais, dividida por 255 e normalizada pelas médias (0,485; 0,456; 0,406) e desvios (0,229; 0,224; 0,225) do ImageNet [5]. Não foram utilizados recorte central ou aumentos aleatórios.')
    figure('preprocessamento','Exemplos das quatro classes no treino. Cada coluna compara a mesma radiografia sem e com CLAHE.',9)
    figure('histogramas_intensidade','Histogramas da mesma imagem de treino, incluindo o preenchimento preto. A frequência relativa descreve intensidades e não mede qualidade diagnóstica.',6.5)
    h('Extração de atributos e treinamento',2)
    p('A ResNet18 utilizou os pesos oficiais IMAGENET1K_V1 [5]. Sua camada final foi substituída por identidade, produzindo 512 atributos. A extração ocorreu em modo de avaliação, sem atualização dos pesos nem das estatísticas de BatchNorm. Cada atributo foi padronizado com média e desvio calculados exclusivamente no treino, com limite inferior de 10 elevado a -6 para o desvio. Uma camada linear com quatro saídas e 2.052 parâmetros treináveis foi ajustada sobre esses vetores.')
    eq(r'p(y=c\mid x)=\operatorname{softmax}(Wz(x)+b)_c,\quad z(x)\in\mathbb{R}^{512}.','Probabilidades da camada linear sobre o vetor de atributos.')
    p(f'O treinamento usou AdamW e entropia cruzada ponderada para reduzir o predomínio das classes mais frequentes. O peso da classe c foi definido por n/(4n_c), considerando apenas o treino. O estado com maior F1 macro de validação foi restaurado; empates foram resolvidos pela menor perda de validação. A parada antecipada limitou a continuidade sem melhoria. As sementes {", ".join(map(str,seeds))} variaram a inicialização e a ordem dos lotes da camada linear, mantendo fixos os dados e o extrator.')
    settings=res['settings']
    table([['Parâmetro','Valor utilizado'],['Extrator','ResNet18, ImageNet, congelado'],['Dimensão dos atributos','512'],['Otimizador','AdamW'],['Taxa de aprendizado',number(settings['lr'],3)],['Decaimento de pesos',number(settings['weight_decay'],2)],['Lote da camada linear',str(settings.get('head_batch_size',128))],['Lote de extração',str(settings['batch_size'])],['Máximo de épocas',str(settings['epochs'])],['Paciência',str(settings['patience'])],['Sementes','; '.join(map(str,settings['seeds']))]],'Parâmetros do experimento executado.')
    figure('curvas_aprendizado','Perda de treino e validação e F1 macro de validação na semente primária. As curvas não usam o conjunto de teste.',7)
    h('Métricas e incerteza',2)
    p('O F1 macro foi a métrica principal por atribuir o mesmo peso às quatro classes. Acurácia representa a proporção global de acertos; acurácia balanceada corresponde à média das revocações por classe. Precisão, revocação e F1 por classe foram examinados em conjunto com matrizes de confusão. A referência trivial prevê sempre a classe majoritária identificada no treino.')
    eq(r'F1_c=\frac{2P_cR_c}{P_c+R_c},\qquad F1_{\mathrm{macro}}=\frac{1}{4}\sum_{c=1}^{4}F1_c.','F1 por classe e F1 macro; divisões indefinidas são tratadas como zero.')
    p('Para analisar ordenação dos escores, calcularam-se AUC ROC e precisão média (AP) por classe no esquema um-contra-os-demais [6, 7]. AP resume a curva precisão-revocação pela ponderação dos incrementos de revocação; não é apresentada como área trapezoidal. As linhas de prevalência dependem da composição do teste. Essas métricas não substituem a avaliação multiclasse por argmax nem indicam um limiar clínico.')
    p(f'O intervalo de 95% para a diferença de F1 macro foi obtido por {boot["n_bootstrap"]} reamostragens pareadas e estratificadas por classe, com semente {boot["seed"]}, nas previsões da semente primária {primary}. Em cada reamostragem, ambas as condições foram avaliadas nas mesmas imagens e calculou-se F1(com CLAHE) menos F1(sem CLAHE). Os percentis 2,5 e 97,5 definiram os limites. O intervalo é condicionado a esse teste e não incorpora dependência entre pacientes nem variação entre divisões.')
    h('Resultados e análise')
    h('Desempenho global e sensibilidade à inicialização',2)
    rows=[['Tratamento','F1 macro: média ± DP','Acurácia média','Acurácia balanceada']]
    rows += [[s['tratamento'],number(s['f1_macro_media'])+' ± '+number(s['f1_macro_dp']),percent(s['acuracia_media']),percent(s['acuracia_balanceada_media'])] for s in summary]
    ref=res['majority_baseline'];rows.append(['Classe majoritária',number(ref['f1_macro']),percent(ref['accuracy']),percent(ref['balanced_accuracy'])])
    table(rows,'Métricas de teste. DP é o desvio padrão entre inicializações da camada linear sobre a mesma divisão.')
    p(f'A condição sem CLAHE obteve F1 macro médio {number(summary[0]["f1_macro_media"])}, enquanto a condição com CLAHE obteve {number(summary[1]["f1_macro_media"])}. A diferença entre as médias foi {number(summary[1]["f1_macro_media"]-summary[0]["f1_macro_media"])}. A referência de classe majoritária apresentou F1 macro {number(ref["f1_macro"])}. As {len(seeds)} inicializações não constituem amostras independentes da população: a base, o extrator e a divisão permanecem constantes.')
    figure('comparacao','F1 macro médio no teste e desvio padrão entre sementes. As barras de erro não representam intervalos de confiança.',7)
    figure('sensibilidade_sementes','F1 macro de cada inicialização nas duas condições. As linhas conectam execuções com a mesma semente.',6.5)
    p(f'Na semente primária, a validação selecionou a condição {NAMES[chosen].lower()}, na época {selected_run["best_epoch"]}, com F1 macro de validação {number(selected_run["val_f1_macro"])}. No teste, essa execução apresentou F1 macro {number(met["f1_macro"])}, acurácia {percent(met["accuracy"])} e acurácia balanceada {percent(met["balanced_accuracy"])}. A seleção ocorreu pela validação, independentemente do resultado de teste.')
    h('Desempenho por classe e padrões de erro',2)
    rows=[['Classe','Precisão','Revocação','F1','Amostras']]
    for name in CLASS_NAMES:
        c=met['classification_report'][name]
        rows.append([name,number(c['precision'],3),number(c['recall'],3),number(c['f1-score'],3),str(int(c['support']))])
    table(rows,'Desempenho por classe do modelo selecionado pela validação, na semente primária.')
    figure('f1_por_classe','F1 por classe das duas condições na semente primária.',6.5)
    figure('matrizes_confusao','Matrizes de confusão em contagens absolutas. Linhas representam a referência; colunas representam a classe prevista.',7)
    figure('matrizes_normalizadas','Matrizes normalizadas por linha. A diagonal corresponde à revocação de cada classe.',7)
    cm=np.array(met['confusion_matrix']);off=cm.copy();np.fill_diagonal(off,0);i,j=np.unravel_index(off.argmax(),off.shape)
    p(f'A maior contagem de erro do modelo selecionado ocorreu de {CLASS_NAMES[i]} para {CLASS_NAMES[j]}, com {off[i,j]} imagens. A normalização por linha distingue o volume absoluto de erros da proporção de erros dentro de cada classe. As categorias descrevem diferenças de alinhamento; a análise visual ilustra exemplos, mas não permite atribuir causas clínicas às classificações incorretas.')
    figure('acertos_erros','Primeiros quatro acertos e primeiros quatro erros na ordem do manifesto de teste, sem seleção por confiança.',9)
    h('Discriminação dos escores',2)
    au=extra['modes']
    p(f'A AUC ROC macro um-contra-os-demais foi {number(au["baseline"]["roc_auc_macro_ovr"])} sem CLAHE e {number(au["clahe"]["roc_auc_macro_ovr"])} com CLAHE, na semente primária. A precisão média macro foi, respectivamente, {number(au["baseline"]["average_precision_macro"])} e {number(au["clahe"]["average_precision_macro"])}. AUC e AP avaliam a ordenação ao variar um limiar binário por classe; o F1 anterior avalia a decisão multiclasse por maior probabilidade. As medidas respondem a aspectos distintos do desempenho.')
    figure('curvas_roc','Curvas ROC por classe, no esquema um-contra-os-demais. A diagonal é a referência de ordenação aleatória.',10)
    figure('curvas_precisao_revocacao','Curvas de precisão-revocação e AP por classe. As linhas horizontais indicam a prevalência da classe no teste.',10)
    h('Incerteza e comportamento das probabilidades',2)
    p(f'Na comparação pareada da semente {primary}, a diferença de F1 macro foi {number(delta)}, com intervalo percentil de 95% [{number(lo)}; {number(hi)}]. {comparison} A direção média observada não deve ser interpretada como superioridade geral entre procedimentos de realce. O histograma apresenta as mesmas {boot["n_bootstrap"]} reamostragens utilizadas para reconstruir e verificar o intervalo previamente salvo.')
    figure('bootstrap_diferenca','Distribuição bootstrap da diferença pareada de F1 macro. A linha em zero indica ausência de diferença; linhas pontilhadas delimitam o intervalo de 95%.',7)
    p('A confiabilidade foi examinada descritivamente por intervalos de largura 0,1 da probabilidade máxima. Em cada intervalo ocupado, comparou-se a probabilidade média com a proporção de classificações corretas. Trata-se de um diagnóstico da confiança da classe vencedora, sem ajuste de calibração. Intervalos pouco povoados podem produzir estimativas instáveis. As probabilidades não foram calibradas e não devem ser interpretadas como risco clínico.')
    figure('confiabilidade','Confiabilidade da classe vencedora nas previsões originais. Nenhum calibrador foi ajustado; contagens por intervalo constam nas análises adicionais.',7)
    h('Discussão e limitações')
    p('A comparação manteve constantes arquitetura, pesos de origem, divisão e treinamento. A ausência de ganho consistente com CLAHE indica que o realce visual, isoladamente, não assegura melhor classificação com esse extrator congelado. Uma possível interpretação é que a modificação das intensidades altere texturas utilizadas pelas representações pré-treinadas. Essa explicação permanece uma hipótese: não foram realizados experimentos de localização ou interpretação de atributos para testá-la.')
    p('O aumento da perda de validação em parte do treinamento, concomitante à redução da perda de treino, é compatível com limitação de generalização da camada linear. A restauração do estado selecionado por F1 de validação evita utilizar simplesmente a última época. O desempenho moderado, especialmente nas classes com maior confusão, evidencia que a tarefa permanece desafiadora no protocolo adotado.')
    p('As principais limitações são ausência de identificação de pacientes, avaliação em uma única divisão e base, inexistência de validação externa ou prospectiva, resolução reduzida, extrator sem ajuste fino e rótulos herdados dos autores sem revisão clínica independente. O agrupamento de cópias exatas não elimina dependência entre exames. Marcas, bordas e diferenças de aquisição podem introduzir atalhos visuais. A reunião dos subtipos sigmoides impede avaliar sua separação.')
    p('As análises adicionais são exploratórias e descrevem o teste reservado, sem confirmação externa. O bootstrap reamostra imagens e pode subestimar incerteza se houver agrupamento desconhecido por paciente. As sementes quantificam apenas a sensibilidade da camada linear. Estudos posteriores devem priorizar identificação de indivíduos, validação externa e localização da região cervical antes de ampliar a busca de arquiteturas ou reivindicar aplicação clínica.')
    h('Conclusões')
    p(f'Foi desenvolvido um procedimento reproduzível para classificação de quatro tipos de curvatura cervical, com auditoria de {n} pares, transferência de aprendizado e comparação controlada de pré-processamento. O F1 macro médio foi maior sem CLAHE, porém o intervalo da diferença pareada incluiu zero. Os resultados não demonstram benefício consistente do realce CLAHE no protocolo considerado. As análises por classe e de escores complementam a medida global e mostram a necessidade de maior controle de generalização. As conclusões restringem-se à base e à divisão avaliadas.')
    h('Reprodutibilidade computacional')
    p(f'A execução original utilizou CPU, Python {res["environment"]["python"]} e levou {number(res["duration_seconds"]/60,1)} minutos nas etapas de extração, treinamento e avaliação, excluindo instalação e preparação. Manifesto, hashes, parâmetros, históricos e previsões foram preservados. As análises ampliadas foram recalculadas a partir desses artefatos, sem novo treinamento. O código inclui configuração JSON, argumentos de linha de comando e verificação de coerência das probabilidades, rótulos e intervalo bootstrap. O arquivo de configuração mantém os valores do protocolo original como padrão.')
    blocks.append({'type':'code','text':'python -m src.pipeline --steps report pdf\npython -m unittest discover -s tests -v'})
    p('O primeiro comando regenera figuras e relatório utilizando os resultados já disponíveis. A reprodução completa, incluindo preparação e treinamento, é descrita no README. Alterações nos parâmetros constituem novos experimentos e devem produzir novos artefatos de avaliação.')
    h('Referências',0)
    refs=[
      ('RAN, Y. et al. A high-quality dataset featuring classified and annotated cervical spine X-ray atlas. Scientific Data, v. 11, art. 625, 2024.','https://doi.org/10.1038/s41597-024-03383-0'),
      ('RAN, Y. et al. Cervical Spine X-ray Atlas (CSXA) V3.0. Science Data Bank, 2024.','https://doi.org/10.57760/sciencedb.15391'),
      ('HE, K. et al. Deep Residual Learning for Image Recognition. Proceedings of CVPR, p. 770-778, 2016.','https://doi.org/10.1109/CVPR.2016.90'),
      ('OPENCV. Histograms - 2: Histogram Equalization. Documentação técnica. Acesso em: 15 dez. 2026.','https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html'),
      ('PYTORCH. Torchvision: resnet18 e ResNet18_Weights. Documentação técnica. Acesso em: 15 dez. 2026.','https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html'),
      ('SCIKIT-LEARN. roc_auc_score. Documentação técnica. Acesso em: 15 dez. 2026.','https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html'),
      ('SCIKIT-LEARN. Precision-Recall. Documentação técnica. Acesso em: 15 dez. 2026.','https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html'),
      ('MARTIALTERRAN. Cervical Spine X-ray Atlas CSXA V3.0: espelho público dos arquivos. Hugging Face. Acesso em: 15 dez. 2026.','https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0')]
    for i,(text,url) in enumerate(refs,1):blocks.append({'type':'reference','number':i,'text':text,'url':url})
    return blocks

def write_markdown(doc,content):
    text=[f'# {content["title"]}','',content['subtitle'],'',f'**{content["author"]}**','',content['course'],'',content['city']+' - '+content['date'],'']
    for b in content['blocks']:
        kind=b['type']
        if kind=='heading':text += [('### ' if b['level']==2 else '## ')+b['text'],'']
        elif kind=='paragraph':text += [b['text'],'']
        elif kind=='figure':text += [f'![{b["caption"]}]({b["file"]})','']
        elif kind=='equation':text += ['$$',b['latex'],'$$','',b['text'],'']
        elif kind=='table':
            text += [b['caption'],'','| '+' | '.join(b['rows'][0])+' |','| '+' | '.join(['---']*len(b['rows'][0]))+' |']
            text += ['| '+' | '.join(row)+' |' for row in b['rows'][1:]]+['']
        elif kind=='code':text += ['```bash',b['text'],'```','']
        elif kind=='reference':text += [f'[{b["number"]}] {b["text"]} {b["url"]}','']
    (doc/'relatorio.md').write_text('\n'.join(text),encoding='utf-8')

if __name__=='__main__':main()
