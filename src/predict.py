"""Classifica uma imagem com um modelo treinado, sem interpretação diagnóstica."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from .common import ROOT, preprocess
from .train import extractor
from .config import parse_arguments

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--save-json',type=Path,help='Grava a saída também em arquivo JSON.')
    args,_=parse_arguments(p,'inference')
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device
    if args.checkpoint is None:
        result=json.loads((args.output_dir/'results.json').read_text(encoding='utf-8'))
        pick=result['selected_by_validation']
        args.checkpoint=args.output_dir/f'models/{pick["mode"]}_seed{pick["seed"]}.pt'
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=extractor(args.weights,device)
    gray=np.asarray(Image.open(args.image).convert('L'))
    pp=ckpt.get('preprocessing',{'clahe_clip':2.0,'clahe_grid':8})
    arr=preprocess(gray,ckpt['mode'],ckpt['size'],**pp)
    x=torch.tensor(arr,dtype=torch.float32)[None,None].repeat(1,3,1,1)/255
    x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    head=nn.Linear(512,len(ckpt['class_names']))
    head.load_state_dict(ckpt['head'])
    head.eval()
    head.to(device)
    with torch.inference_mode():
        f=model(x.to(device))
        probabilities=head((f-ckpt['mean'].to(device))/ckpt['std'].to(device)).softmax(1)[0].cpu()
    result={'predicted_class':ckpt['class_names'][int(probabilities.argmax())],
                      'probabilities':dict(zip(ckpt['class_names'],probabilities.tolist())),
                      'note':'Probabilidades do modelo não calibradas; experimento acadêmico.'}
    serialized=json.dumps(result,ensure_ascii=False,indent=2)
    if args.save_json:
        args.save_json.parent.mkdir(parents=True,exist_ok=True)
        args.save_json.write_text(serialized,encoding='utf-8')
    print(serialized)

if __name__=='__main__':
    main()
