"""Baixa dados públicos do espelho, verificando a identidade dos arquivos."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import DEFAULT_CONFIG, load_config

BASE='https://huggingface.co/datasets/MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0/resolve/main/'
EXPECTED={
 'datasets.xlsx':'caf7c6464153fd41f438ee831c05737ce2c927861f6ac75e9b5d962a7dc278c8',
 'datasets-PNG.zip':'a47ac3fd02d9fb92fd1bb72bf00d1788c4e068c57c8a57ebcbe17f937f116466',
}

def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def download(name,dest):
    if not dest.exists():
        print(f'Baixando {name}...',flush=True)
        temp=dest.with_suffix(dest.suffix+'.part')
        urllib.request.urlretrieve(BASE+name+'?download=true',temp)
        temp.replace(dest)
    if checksum(dest)!=EXPECTED[name]:
        raise ValueError(f'Checksum divergente: {dest}. Não use este arquivo sem revisar a origem.')
    print(f'Verificado: {dest}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only-labels',action='store_true')
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--raw-dir',type=Path,help='Diretório de destino alternativo para os dois arquivos.')
    args=p.parse_args()
    config=load_config(args.config)
    labels=args.raw_dir/'datasets.xlsx' if args.raw_dir else config['paths']['labels']
    images=args.raw_dir/'datasets-PNG.zip' if args.raw_dir else config['paths']['images_zip']
    labels.parent.mkdir(parents=True,exist_ok=True)
    images.parent.mkdir(parents=True,exist_ok=True)
    download('datasets.xlsx',labels)
    if not args.only_labels:
        download('datasets-PNG.zip',images)

if __name__=='__main__': main()
