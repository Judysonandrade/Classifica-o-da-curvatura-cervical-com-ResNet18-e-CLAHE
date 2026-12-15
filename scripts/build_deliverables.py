"""Cria notebook autossuficiente e um ZIP leve para entrega."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED_NAMES = {'apresentacao.md', 'roteiro_apresentacao.md',
                  'capa_radiografia.png', 'exemplo_baseline.png', 'exemplo_clahe.png'}

def source_files():
    files=[ROOT/'README.md',ROOT/'requirements.txt',ROOT/'run_local.py',ROOT/'.gitignore']
    for folder in ['src','scripts','tests']:
        files += sorted((ROOT/folder).glob('*.py'))
    files += sorted((ROOT/'config').glob('*.json'))
    if (ROOT/'docs/proveniencia.md').exists(): files.append(ROOT/'docs/proveniencia.md')
    return files

def notebook():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for p in source_files(): z.write(p,p.relative_to(ROOT).as_posix())
    encoded=base64.b64encode(buf.getvalue()).decode()
    cells=[]
    def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
    def code(s): cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)})
    md('''# Curvatura cervical: ResNet18 e CLAHE

Judyson Andrade Justino

ECT3695 - APRENDIZADO PROFUNDO (DEEP LEARNING)

**Pergunta:** realçar o contraste com CLAHE melhora o F1 macro de classificação da curvatura cervical?

Este notebook contém o código do experimento e o arquivo de configuração. Execute as células em ordem para reproduzir a preparação, o treinamento e a avaliação. As métricas da execução de referência constam no relatório e nos CSVs/JSONs do repositório. As saídas deste notebook correspondem à sessão em que ele for executado.

No Colab, escolha GPU em **Ambiente de execução → Alterar tipo de ambiente de execução** se houver disponibilidade. O download dos dados ocupa aproximadamente 1,4 GB e o treinamento pode demorar mais em CPU. A tarefa classifica curvatura, sem diagnóstico de doença.
''')
    code("""from pathlib import Path
import base64, io, zipfile, os
ROOT = Path('/content/csxa_projeto') if Path('/content').exists() else Path.cwd()/'csxa_projeto'
ROOT.mkdir(parents=True, exist_ok=True)
"""+f"payload = '{encoded}'\n"+"""with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    for item in z.infolist():
        target = (ROOT/item.filename).resolve()
        if not target.is_relative_to(ROOT.resolve()):
            raise ValueError('Caminho inválido no pacote de código')
    z.extractall(ROOT)
os.chdir(ROOT)
print('Projeto disponível em', ROOT)
""")
    md('## 1. Dependências e ambiente\n\nA instalação pode exigir reiniciar o ambiente caso existam bibliotecas previamente importadas com versões incompatíveis. Em uma sessão nova, execute antes de importar os pacotes científicos.')
    code('%pip install -q -r requirements.txt\n')
    code("""import torch, torchvision, sys
print('Python:', sys.version)
print('PyTorch:', torch.__version__, '| Torchvision:', torchvision.__version__)
print('GPU:', torch.cuda.is_available())
""")
    md('''## 2. Baixar e verificar os dados

Fonte original: [Science Data Bank](https://doi.org/10.57760/sciencedb.15391). Download automático pelo [espelho público](https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0). O código confere os hashes da versão usada no trabalho. A licença informada é CC BY 4.0; mantenha as referências.

Se já tiver os dois arquivos, coloque-os em `data/raw/` antes desta célula. O script confere os arquivos existentes, sem baixá-los novamente. Não é necessário baixar os JSONs.
''')
    code('!python scripts/download_data.py\n')
    md('''## 3. Auditoria, processamento e divisão

Os rótulos originais 3 e 4 são reunidos em Sigmoide. Somente pares com número, sexo e idade iguais entram na análise. Imagens divergentes são registradas e excluídas. A divisão usa grupos de cópias exatas; não há identificador de paciente na planilha básica. Se você obtiver esse identificador, use `--patient-map arquivo.csv` antes de treinar.
''')
    code('!python -m src.prepare --zip data/raw/datasets-PNG.zip\n')
    code("""import pandas as pd, json
display(pd.read_csv('data/processed/manifest.csv').groupby(['class_name','split']).size().unstack())
print(json.dumps(json.load(open('data/processed/audit.json', encoding='utf-8')), ensure_ascii=False, indent=2))
""")
    md('''## 4. Treinar e avaliar os dois tratamentos

ResNet18 com pesos oficiais ImageNet, congelada; padronização de atributos ajustada no treino e cabeça linear com perda ponderada. São usadas as mesmas imagens e divisões nos dois tratamentos. A melhor época é escolhida por F1 macro de validação. O teste não escolhe hiperparâmetros.

As sementes 42, 43 e 44 variam a cabeça, mantendo o extrator e a divisão. A comparação principal é a semente 42. O comando baixa automaticamente os pesos oficiais se ainda não estiverem no cache do PyTorch.
''')
    code('!python -m src.train --epochs 150 --patience 25 --seeds 42 43 44\n')
    md('## 5. Verificar e gerar o relatório\n\nAs verificações comparam as métricas aos CSVs de previsões e checam o isolamento dos grupos. O relatório é gerado somente após existir uma execução completa.')
    code('!python -m unittest discover -s tests -v\n!python -m src.report\n!python scripts/make_pdf.py\n')
    code("""from IPython.display import display, Markdown, Image
display(pd.read_csv('outputs/comparison.csv'))
display(Image(filename='docs/figures/comparacao.png'))
display(Image(filename='docs/figures/matrizes_confusao.png'))
display(Markdown(Path('docs/relatorio.md').read_text(encoding='utf-8')))
""")
    md('''## 6. Demonstração de inferência

Esta célula extrai uma imagem do conjunto de teste para demonstrar a execução. Não é um novo conjunto externo nem uma validação adicional. A predição usa o tratamento selecionado pela validação na semente primária. As probabilidades não foram calibradas.
''')
    code("""import zipfile
manifest = pd.read_csv('data/processed/manifest.csv', dtype={'sample_id':str})
sample = manifest[manifest.split.eq('test')].iloc[0]
with zipfile.ZipFile('data/raw/datasets-PNG.zip') as z:
    Path('exemplo_teste.png').write_bytes(z.read(sample.zip_member))
print('Referência:', sample.class_name)
display(Image(filename='exemplo_teste.png', width=250))
""")
    code('!python -m src.predict exemplo_teste.png\n')
    md('''## 7. Baixar a entrega

O pacote contém código, relatório, figuras, métricas, modelos da camada linear e notebook. Dados brutos e pesos oficiais da ResNet18 são obtidos separadamente. O código e os resultados de referência estão disponíveis em https://github.com/Judysonandrade/Classifica-o-da-curvatura-cervical-com-ResNet18-e-CLAHE.
''')
    code("""!python scripts/build_deliverables.py
from google.colab import files
files.download('entrega/Projeto_CSXA_Relatorio_Codigo.zip')
""")
    doc={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'},'colab':{'name':'CSXA_Colab.ipynb','provenance':[]}},'cells':cells}
    for i,c in enumerate(cells): c['id']=f'csxa-{i:03d}'
    (ROOT/'CSXA_Colab.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding='utf-8')

def bundle():
    folder=ROOT/'entrega'; folder.mkdir(exist_ok=True)
    files=source_files()+[ROOT/'CSXA_Colab.ipynb']
    for sub in ['docs','outputs','data/processed']:
        for p in (ROOT/sub).rglob('*'):
            if not p.is_file() or p.suffix in {'.npy','.pyc','.aux','.log','.out','.xdv','.synctex'} or '__pycache__' in p.parts: continue
            if p.name in {'results_partial.json'} or p.name.startswith('features_'): continue
            if p.name in EXCLUDED_NAMES: continue
            files.append(p)
    for p in [ROOT/'requirements-execucao.txt']:
        if p.exists(): files.append(p)
    path=folder/'Projeto_CSXA_Relatorio_Codigo.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            z.write(p,'Projeto_CSXA/'+p.relative_to(ROOT).as_posix())
    print(f'Pacote gerado: {path} ({path.stat().st_size/1024**2:.1f} MB)')

if __name__=='__main__':
    notebook()
    bundle()
