"""Funções compartilhadas e caminhos relativos à raiz do projeto."""
from pathlib import Path
import json
import random
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ['Lordótica', 'Retificada', 'Sigmoide', 'Cifótica']
DATASET_URL = 'https://www.scidb.cn/en/detail?dataSetId=8e3b3d5e60a348ba961e19d48b881c90'
MIRROR_URL = 'https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0'

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def square_image(gray, size=160):
    """Redimensiona sem deformar a anatomia e preenche com preto."""
    import cv2
    h, w = gray.shape
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), dtype=np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y+nh, x:x+nw] = resized
    return out

def preprocess(gray, mode='baseline', size=160, clahe_clip=2.0, clahe_grid=8):
    import cv2
    if mode not in {'baseline', 'clahe'}:
        raise ValueError(f'Tratamento inválido: {mode}')
    # CLAHE no campo original, antes do preenchimento: evita incluir a borda artificial.
    if mode == 'clahe':
        if clahe_clip <= 0 or clahe_grid < 1:
            raise ValueError('O limite e a grade de CLAHE devem ser positivos.')
        gray = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid)).apply(gray)
    return square_image(gray, size)
