# Classificação da Curvatura Cervical com ResNet18 e CLAHE

**Autor:** Judyson Andrade Justino  
**Disciplina:** ECT3695 - APRENDIZADO PROFUNDO (DEEP LEARNING)  
**Data:** 15 de dezembro de 2026

## Objetivo

Investigar o efeito da equalização adaptativa de histogramas com limitação de contraste (CLAHE) na classificação de quatro categorias de curvatura cervical em radiografias do CSXA V3.0. O estudo compara dois tratamentos de imagem com a mesma divisão dos dados, uma ResNet18 pré-treinada e congelada e uma camada linear supervisionada.

As classes são **Lordótica**, **Retificada**, **Sigmoide** e **Cifótica**. Os dois subtipos sigmoides da base original foram agregados antes da avaliação. A tarefa estima a categoria de curvatura; as previsões não constituem diagnóstico clínico.

## Documentação e execução

Esta publicação disponibiliza o código-fonte, a configuração e o notebook de reprodução. O relatório PDF e os artefatos da execução de referência acompanham o pacote de entrega acadêmica.

- [Notebook para Google Colab](CSXA_Colab.ipynb).
- [Configuração do experimento](config/experiment.json).

A auditoria confirmou **4.961 pares imagem-rótulo**: 3.543 no treino, 709 na validação e 709 no teste. Foram excluídas duas imagens com divergência de idade no nome; 37 registros da planilha não possuíam imagem no ZIP.

| Condição | F1 macro médio ± DP | Acurácia média | Acurácia balanceada média |
| --- | ---: | ---: | ---: |
| Sem CLAHE | 0,5194 ± 0,0036 | 55,15% | 53,42% |
| Com CLAHE | 0,4920 ± 0,0139 | 52,70% | 51,35% |
| Classe majoritária | 0,1288 | 34,70% | 25,00% |

DP representa a variação entre três inicializações da camada linear sobre a mesma divisão. Na semente primária 42, a diferença de F1 macro (com CLAHE menos sem CLAHE) foi **-0,0289**, com intervalo bootstrap de 95% **[-0,0686; 0,0111]**. O intervalo inclui zero, portanto este teste não estabelece benefício consistente de CLAHE.

O relatório apresenta **14 figuras**: distribuição das classes, processamento das imagens, histogramas de intensidade, curvas de aprendizado, comparação global, sensibilidade às sementes, F1 por classe, matrizes de confusão absolutas e normalizadas, curvas ROC, curvas de precisão-revocação, distribuição bootstrap, confiabilidade e exemplos de acertos e erros. As análises adicionais utilizam as previsões reservadas, sem novo ajuste pelo teste.

## Instalação

A execução de referência utilizou Python 3.13.1. As versões efetivamente empregadas no treinamento estão em [requirements-execucao.txt](requirements-execucao.txt). Recomenda-se um ambiente virtual e uma instalação de PyTorch compatível com o hardware disponível.

```bash
git clone https://github.com/Judysonandrade/Classifica-o-da-curvatura-cervical-com-ResNet18-e-CLAHE.git
cd Classifica-o-da-curvatura-cervical-com-ResNet18-e-CLAHE
python -m venv .venv
```

Ative o ambiente conforme o sistema operacional:

```powershell
# Windows PowerShell
.venv/Scripts/Activate.ps1
```

```bash
# Linux ou macOS
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

## Dados

O script de download utiliza um espelho público e verifica os hashes SHA-256 dos arquivos da versão analisada. O ZIP de imagens ocupa aproximadamente 1,4 GB; a planilha ocupa aproximadamente 17 MB. As anotações JSON de pontos não são necessárias para a classificação aqui implementada.

```bash
python scripts/download_data.py
```

Se os dados já estiverem disponíveis em outro diretório, informe os caminhos em `config/experiment.json` ou utilize `--zip` e `--labels` na preparação. O código lê as imagens diretamente do ZIP e não extrai o arquivo inteiro para o disco.

## Reprodução completa

```bash
python -m src.pipeline --steps download prepare train report pdf
python -m unittest discover -s tests -v
```

As etapas também podem ser executadas separadamente:

```bash
python -m src.prepare
python -m src.train
python -m src.report
python scripts/make_pdf.py
```

O relatório em PDF acompanha o pacote de entrega acadêmica. A reprodução não é necessária para sua leitura. Para regenerar figuras e texto **sem treinar novamente**, baixe os dados e execute a preparação com a configuração original antes de gerar o relatório:

```bash
python -m src.pipeline --steps download prepare report pdf
```

A geração dos gráficos de exemplos e histogramas utiliza os arrays produzidos pela preparação. As análises verificam se os identificadores do teste permanecem iguais aos das previsões salvas; uma divisão incompatível é rejeitada.

## Configuração e argumentos

O arquivo [config/experiment.json](config/experiment.json) centraliza caminhos, pré-processamento, treinamento e identificação do relatório. Caminhos relativos são resolvidos a partir da raiz do projeto, independentemente do diretório de onde o comando é chamado. Argumentos explícitos têm precedência sobre o JSON.

| Seção | Parâmetros principais |
| --- | --- |
| `paths` | ZIP, planilha, diretórios de dados processados, resultados e relatório; pesos locais opcionais |
| `preparation` | resolução, semente, número de partes da divisão, limite e grade de CLAHE |
| `training` | épocas, paciência, taxa de aprendizado, regularização, lotes, sementes, dispositivo e bootstrap |
| `report` | autoria, disciplina, local, data, título e resolução das figuras |

Exemplos de alterações para novos experimentos:

```bash
python -m src.prepare --zip caminho/datasets-PNG.zip --labels caminho/datasets.xlsx
python -m src.prepare --processed-dir data/experimento_224 --size 224 --clahe-clip 3.0
python -m src.train --processed-dir data/experimento_224 --output-dir outputs/experimento_224 --epochs 100 --head-batch-size 64
python -m src.report --processed-dir data/experimento_224 --output-dir outputs/experimento_224 --report-dir docs/experimento_224
python -m src.pipeline --config config/experiment.json --steps report pdf
```

Os resultados publicados pertencem à configuração de referência. Modificações nos parâmetros definem novos experimentos e não devem ser apresentadas como reprodução idêntica. A preparação registra os parâmetros de CLAHE; o cache de atributos considera manifesto, resolução, pesos e pré-processamento.

Se houver um identificador confiável de paciente, forneça um CSV com as colunas `sample_id,patient_id`:

```bash
python -m src.prepare --patient-map pacientes.csv
```

O programa mantém juntos os registros do mesmo paciente e cópias exatas. A avaliação de referência não dispunha desse identificador.

## Protocolo de referência

1. Pareamento exato entre PNG e número, sexo e idade da planilha; exclusão de divergências sem correção por inferência.
2. Tons de cinza; CLAHE opcional com limite 2,0 e grade 8 × 8; ajuste proporcional para 160 × 160; preenchimento preto, três canais e normalização ImageNet.
3. Divisão em sete partes, com cinco para treino, uma para validação e uma para teste, semente 42 e agrupamento por hash dos pixels.
4. ResNet18 `IMAGENET1K_V1` congelada, atributos de dimensão 512 e padronização ajustada apenas no treino.
5. Camada linear de quatro saídas; AdamW, taxa 0,001, decaimento 0,01, lotes de 128 e entropia cruzada ponderada por classe.
6. Até 150 épocas, paciência de 25 e restauração da época selecionada por F1 macro de validação. Sementes da camada linear: 42, 43 e 44.
7. Teste reservado; comparação principal na semente 42 e 2.000 reamostragens pareadas e estratificadas por classe, semente 123.

## Inferência

```bash
python -m src.predict caminho/radiografia.png
python -m src.predict caminho/radiografia.png --checkpoint outputs/models/baseline_seed42.pt --save-json predicao.json
```

Sem `--checkpoint`, utiliza-se a condição selecionada pela validação na semente primária. Os modelos da camada linear estão em `outputs/models/`. Os pesos oficiais da ResNet18 são obtidos automaticamente pelo Torchvision ou podem ser fornecidos com `--weights caminho/resnet18-f37072fd.pth`. As probabilidades de saída não foram calibradas.

## Geração do PDF

O arquivo `docs/relatorio.tex` é gerado a partir das análises e compilado com **Tectonic**, preservando a tipografia LaTeX, a capa e o estilo das tabelas. O compilador deve estar no `PATH` para utilizar essa opção:

```bash
python scripts/make_pdf.py --engine tectonic
```

Na ausência de Tectonic, a seleção automática utiliza uma alternativa em ReportLab com organização semelhante. O PDF de referência foi compilado em LaTeX. Figuras são exportadas em PNG e PDF vetorial; os gráficos vetoriais são utilizados na compilação LaTeX.

## Estrutura

```text
config/              configuração do experimento
src/                 preparação, treinamento, inferência, análises e orquestração
scripts/             download, PDF, notebook e pacote de distribuição
tests/               verificações de integridade, isolamento e coerência
data/processed/      manifesto e auditoria
outputs/             métricas, históricos, previsões, análises e modelos da camada linear
docs/                relatório PDF, Markdown, LaTeX, figuras e proveniência
CSXA_Colab.ipynb     notebook autossuficiente
```

Dados brutos, arrays de imagens, atributos intermediários, bibliotecas locais e pesos oficiais da ResNet18 não são versionados. O notebook incorpora o código e a configuração para permitir execução no Colab. Os modelos da camada linear e as previsões são gerados localmente durante a execução.

## Limitações

A divisão controla cópias exatas, mas não garante independência entre pacientes. A avaliação utiliza uma base e uma divisão, sem validação externa ou prospectiva. A resolução é reduzida e o extrator permanece congelado. As sementes não representam amostras independentes da população. As análises ROC, precisão-revocação e de confiabilidade são descritivas; nenhum calibrador ou limiar clínico foi ajustado.

## Referências e licença dos dados

- Ran et al. (2024). [A high-quality dataset featuring classified and annotated cervical spine X-ray atlas](https://doi.org/10.1038/s41597-024-03383-0).
- [CSXA V3.0 - Science Data Bank](https://doi.org/10.57760/sciencedb.15391), licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90).
- [ResNet18 - Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [CLAHE - OpenCV](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html).
- [AUC ROC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) e [precisão-revocação](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html) - scikit-learn.
- [Espelho público dos arquivos](https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0).

As radiografias apresentadas nas figuras derivam do CSXA V3.0; foram convertidas para tons de cinza, redimensionadas e, na condição correspondente, processadas por CLAHE. O dataset não é redistribuído integralmente neste repositório.
