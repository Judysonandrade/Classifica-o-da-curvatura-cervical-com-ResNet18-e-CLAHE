"""Audita a planilha, prepara imagens e fixa a divisão do experimento."""
import argparse
import hashlib
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from .common import ROOT, CLASS_NAMES, preprocess, save_json
from .config import parse_arguments, positive

LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 2, 5: 3}

def read_labels(path):
    book = pd.ExcelFile(path)
    table = pd.read_excel(book, sheet_name=book.sheet_names[0], header=1, usecols=range(5))
    table.columns = ['number', 'sex', 'age', 'disease', 'curvature']
    table = table.apply(pd.to_numeric, errors='coerce').dropna(subset=['number'])
    if table[['number', 'sex', 'age', 'curvature']].isna().any().any():
        raise ValueError('Há registros sem identificador, idade, sexo ou curvatura.')
    table['disease'] = table['disease'].fillna(-1)
    table = table.astype(int)
    if table.number.duplicated().any():
        raise ValueError('Identificadores repetidos na planilha. Revisão manual necessária.')
    unknown = set(table.curvature) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f'Classes não reconhecidas: {unknown}')
    table['sample_id'] = table.apply(lambda r: f'{r.number:04d}{r.sex}{r.age:02d}', axis=1)
    table['label'] = table.curvature.map(LABEL_MAP)
    return table, book.sheet_names

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip', type=Path, help='ZIP de imagens; também configurável no JSON.')
    p.add_argument('--labels', type=Path, default=ROOT/'data/raw/datasets.xlsx')
    p.add_argument('--size', type=int, default=160)
    p.add_argument('--patient-map', type=Path, help='CSV opcional: sample_id,patient_id')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--processed-dir', type=Path, default=ROOT/'data/processed')
    p.add_argument('--folds', type=int, default=7)
    p.add_argument('--clahe-clip', type=float, default=2.0)
    p.add_argument('--clahe-grid', type=int, default=8)
    args, _ = parse_arguments(p, 'preparation')
    positive(args.size, 'Resolução')
    if args.folds < 3:
        raise ValueError('São necessárias pelo menos três partes para treino, validação e teste.')
    if args.zip is None or not args.zip.is_file():
        raise FileNotFoundError('Informe um ZIP existente em --zip ou paths.images_zip no JSON.')
    out = args.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    frame, sheets = read_labels(args.labels)
    zip_hash = hashlib.sha256()
    with args.zip.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            zip_hash.update(block)
    rows, baseline, clahe = [], [], []
    with zipfile.ZipFile(args.zip) as z:
        entries = {Path(n).stem: n for n in z.namelist() if n.lower().endswith('.png')}
        missing = sorted(set(entries) - set(frame.sample_id))
        # Não infere equivalência quando idade/sexo no nome divergem da planilha.
        # Esses casos ficam fora da análise e aparecem explicitamente na auditoria.
        absent = sorted(set(frame.sample_id) - set(entries))
        for r in frame.sort_values('sample_id').itertuples(index=False):
            if r.sample_id not in entries:
                continue
            with Image.open(io.BytesIO(z.read(entries[r.sample_id]))) as img:
                gray = np.asarray(img.convert('L'))
            raw_hash = hashlib.sha256(str(gray.shape).encode()+gray.tobytes()).hexdigest()
            rows.append({'sample_id': r.sample_id, 'zip_member': entries[r.sample_id],
                         'label': r.label, 'class_name': CLASS_NAMES[r.label],
                         'original_curvature': r.curvature, 'width': gray.shape[1],
                         'height': gray.shape[0], 'pixel_hash': raw_hash})
            baseline.append(preprocess(gray, 'baseline', args.size))
            clahe.append(preprocess(gray, 'clahe', args.size, args.clahe_clip, args.clahe_grid))
            if len(rows) % 500 == 0:
                print(f'Preparadas {len(rows)} imagens', flush=True)
    df = pd.DataFrame(rows)
    # União transitiva: qualquer cópia exata e qualquer paciente fornecido permanecem juntos.
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(b)] = find(a)
    for ids in df.groupby('pixel_hash').groups.values():
        ids = list(ids)
        for i in ids[1:]:
            union(ids[0], i)
    patient_grouping = False
    if args.patient_map:
        pm = pd.read_csv(args.patient_map, dtype=str)
        if pm.sample_id.duplicated().any() or pm.patient_id.isna().any():
            raise ValueError('Mapa de pacientes inválido.')
        df = df.merge(pm[['sample_id', 'patient_id']], on='sample_id', how='left', validate='one_to_one')
        if df.patient_id.isna().any():
            raise ValueError('Mapa de pacientes incompleto.')
        for ids in df.groupby('patient_id').groups.values():
            ids = list(ids)
            for i in ids[1:]:
                union(ids[0], i)
        patient_grouping = True
    df['group_id'] = [find(i) for i in range(len(df))]
    if df.groupby('pixel_hash').label.nunique().max() > 1:
        raise ValueError('Cópias exatas com rótulos diferentes. Revisão necessária.')
    split = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    df['split'] = 'train'
    for fold, (_, indices) in enumerate(split.split(df, df.label, df.group_id)):
        if fold < 2:
            df.loc[indices, 'split'] = ['test', 'val'][fold]
    for name, sub in df.groupby('split'):
        if sub.label.nunique() != len(CLASS_NAMES):
            raise ValueError(f'O conjunto {name} não contém todas as classes.')
    if df.groupby('group_id').split.nunique().max() != 1:
        raise AssertionError('Vazamento de grupo na divisão.')
    df.to_csv(out/'manifest.csv', index=False, encoding='utf-8')
    np.save(out/'images_baseline.npy', np.stack(baseline))
    np.save(out/'images_clahe.npy', np.stack(clahe))
    audit = {'n_images': len(df), 'class_names': CLASS_NAMES, 'size': args.size,
             'preprocessing': {'clahe_clip': args.clahe_clip, 'clahe_grid': args.clahe_grid},
             'folds': args.folds,
             'sheets': sheets, 'label_mapping': LABEL_MAP,
             'exact_duplicate_excess': int(len(df)-df.pixel_hash.nunique()),
             'patient_grouping': patient_grouping,
             'excluded_images_without_exact_metadata_match': missing,
             'spreadsheet_records': len(frame),
             'zip_images': len(entries),
             'spreadsheet_numbers_without_image': sorted(set(frame.number)-{int(k[:4]) for k in entries}),
             'missing_images_from_spreadsheet': absent,
             'images_zip_sha256': zip_hash.hexdigest(),
             'labels_sha256': hashlib.sha256(args.labels.read_bytes()).hexdigest(),
             'split_seed': args.seed,
             'counts': pd.crosstab(df.class_name, df.split).to_dict(),
             'original_label_counts': {str(k): int(v) for k,v in df.original_curvature.value_counts().items()},
             'limitations': ['Não há identificador de paciente na planilha básica; nomes codificam número, sexo e idade.',
                             'Agrupamento por cópias exatas não garante independência entre pacientes.' ] if not patient_grouping else []}
    save_json(out/'audit.json', audit)
    print(pd.crosstab(df.class_name, df.split).to_string(), flush=True)
    print(f'Dados preparados em {out}', flush=True)

if __name__ == '__main__':
    main()
