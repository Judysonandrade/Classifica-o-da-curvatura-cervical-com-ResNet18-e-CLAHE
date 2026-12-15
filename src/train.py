"""Extrai atributos profundos e treina uma cabeça linear com avaliação reservada."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from .common import ROOT, CLASS_NAMES, save_json, seed_everything
from .config import parse_arguments, positive

class ImageArray(Dataset):
    def __init__(self, path):
        self.images = np.load(path, mmap_mode='r')
    def __len__(self):
        return len(self.images)
    def __getitem__(self, index):
        # Cópia evita tensores sobre memória somente leitura.
        x = torch.tensor(np.array(self.images[index]), dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)/255
        return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def metrics(y, pred):
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'f1_macro': float(f1_score(y, pred, labels=range(4), average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(y, pred, labels=range(4)).tolist(),
            'classification_report': classification_report(y, pred, labels=range(4), target_names=CLASS_NAMES, output_dict=True, zero_division=0)}

def extractor(weights_path, device):
    if weights_path:
        model = resnet18(weights=None)
        state = torch.load(weights_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
    else:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    return model.eval().to(device)

def extract(model, mode, batch_size, device, out, signature, processed_dir=None):
    dest = out/f'features_{mode}.npy'
    meta = out/f'features_{mode}.json'
    if dest.exists() and meta.exists() and json.loads(meta.read_text()) == signature:
        return np.load(dest)
    processed_dir = Path(processed_dir or ROOT/'data/processed')
    loader = DataLoader(ImageArray(processed_dir/f'images_{mode}.npy'), batch_size=batch_size, shuffle=False, num_workers=0)
    features = []
    start = time.time()
    with torch.inference_mode():
        for step, x in enumerate(loader):
            features.append(model(x.to(device)).cpu().numpy())
            if step % 20 == 0:
                print(f'{mode}: lote {step+1}/{len(loader)} ({time.time()-start:.0f}s)', flush=True)
    values = np.concatenate(features)
    np.save(dest, values)
    save_json(meta, signature)
    return values

def train_head(features, frame, seed, args, device):
    seed_everything(seed)
    train = frame.split.eq('train').to_numpy()
    val = frame.split.eq('val').to_numpy()
    # Estatísticas ajustadas exclusivamente sobre o treino.
    mean = features[train].mean(axis=0)
    std = np.maximum(features[train].std(axis=0), 1e-6)
    x = torch.tensor((features-mean)/std, dtype=torch.float32, device=device)
    y = torch.tensor(frame.label.to_numpy(), dtype=torch.long, device=device)
    train_ix = torch.tensor(np.flatnonzero(train), device=device)
    val_ix = torch.tensor(np.flatnonzero(val), device=device)
    counts = np.bincount(frame.loc[train,'label'], minlength=4)
    weights = torch.tensor(len(train_ix)/(4*counts), dtype=torch.float32, device=device)
    head = nn.Linear(features.shape[1], 4).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_score, best_loss, best_epoch, best_state = -1, float('inf'), 0, None
    history = []
    for epoch in range(1, args.epochs+1):
        head.train()
        order = train_ix[torch.randperm(len(train_ix), device=device)]
        total = 0.
        for ids in order.split(args.head_batch_size):
            optimizer.zero_grad()
            loss = loss_fn(head(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        head.eval()
        with torch.no_grad():
            logits = head(x[val_ix])
            val_loss = loss_fn(logits, y[val_ix]).item()
            val_pred = logits.argmax(1).cpu().numpy()
        score = f1_score(y[val_ix].cpu().numpy(), val_pred, labels=range(4), average='macro', zero_division=0)
        history.append({'epoch':epoch, 'train_loss':total/len(train_ix), 'val_loss':val_loss, 'val_f1_macro':float(score)})
        if score > best_score or (score == best_score and val_loss < best_loss):
            best_score, best_loss, best_epoch = float(score), val_loss, epoch
            best_state = copy.deepcopy(head.state_dict())
        if epoch-best_epoch >= args.patience:
            break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probabilities = head(x).softmax(1).cpu().numpy()
    checkpoint = {'head': {k:v.cpu() for k,v in best_state.items()},
                  'mean': torch.tensor(mean), 'std': torch.tensor(std),
                  'class_names': CLASS_NAMES, 'seed':seed, 'best_epoch':best_epoch}
    return checkpoint, history, probabilities, best_score

def paired_bootstrap(y, a, b, n=2000, seed=123):
    rng = np.random.default_rng(seed)
    # Reamostragem pareada por classe; preserva a distribuição do teste.
    bins = [np.flatnonzero(y==k) for k in range(4)]
    deltas=[]
    for _ in range(n):
        ix = np.concatenate([rng.choice(v,len(v),replace=True) for v in bins])
        deltas.append(f1_score(y[ix],b[ix],labels=range(4),average='macro',zero_division=0)-f1_score(y[ix],a[ix],labels=range(4),average='macro',zero_division=0))
    return {'delta_f1_macro_clahe_minus_baseline':float(f1_score(y,b,labels=range(4),average='macro')-f1_score(y,a,labels=range(4),average='macro')),
            'ci95':np.quantile(deltas,[.025,.975]).tolist(), 'n_bootstrap':n,
            'unit':'imagem; não substitui validação por paciente', 'seed':seed}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path)
    p.add_argument('--epochs',type=int,default=150)
    p.add_argument('--patience',type=int,default=25)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--processed-dir',type=Path,default=ROOT/'data/processed')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
    p.add_argument('--head-batch-size',type=int,default=128)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--bootstrap-seed',type=int,default=123)
    args,_=parse_arguments(p,'training')
    for key in ['epochs','patience','batch_size','head_batch_size','threads','bootstrap','lr']:
        positive(getattr(args,key),key)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Informe sementes distintas e não vazias.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA foi solicitada, mas não está disponível.')
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    frame=pd.read_csv(args.processed_dir/'manifest.csv',dtype={'sample_id':str})
    audit=json.loads((args.processed_dir/'audit.json').read_text(encoding='utf-8'))
    out=args.output_dir
    (out/'models').mkdir(parents=True,exist_ok=True)
    manifest_hash=hashlib.sha256((args.processed_dir/'manifest.csv').read_bytes()).hexdigest()
    signature={'manifest_sha256':manifest_hash,'size':audit['size'],'weights':'ResNet18_Weights.IMAGENET1K_V1',
               'weights_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else 'torchvision-managed',
               'preprocess_version':1,
               'preprocessing':audit.get('preprocessing',{'clahe_clip':2.0,'clahe_grid':8})}
    start=time.time()
    seed_everything(42)
    backbone=extractor(args.weights,device)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    results={'settings':settings,'signature':signature,'device':str(device),'runs':[],
             'environment':{'python':platform.python_version(),'platform':platform.platform(),
                            'packages':{m:importlib.metadata.version(m) for m in ['torch','torchvision','numpy','pandas','scikit-learn','Pillow']}}}
    test=frame.split.eq('test').to_numpy()
    train=frame.split.eq('train').to_numpy()
    majority=int(frame.loc[train,'label'].value_counts().index[0])
    results['majority_baseline']=metrics(frame.loc[test,'label'],np.full(test.sum(),majority))
    predictions={}
    for mode in ['baseline','clahe']:
        feats=extract(backbone,mode,args.batch_size,device,out,signature,args.processed_dir)
        if feats.shape != (len(frame),512):
            raise ValueError('Atributos incompatíveis com o manifesto.')
        for seed in args.seeds:
            ckpt,history,probs,val_score=train_head(feats,frame,seed,args,device)
            ckpt.update({'mode':mode,'size':audit['size'],'signature':signature,
                         'preprocessing':signature['preprocessing']})
            torch.save(ckpt,out/f'models/{mode}_seed{seed}.pt')
            save_json(out/f'history_{mode}_seed{seed}.json',history)
            pred=probs.argmax(1)
            run={'mode':mode,'seed':seed,'best_epoch':ckpt['best_epoch'],'val_f1_macro':val_score,
                 'test':metrics(frame.loc[test,'label'].to_numpy(),pred[test])}
            results['runs'].append(run)
            predictions[(mode,seed)]=pred[test]
            pf=frame.loc[test,['sample_id','label','class_name']].copy()
            pf['prediction']=pred[test]
            for k in range(4):
                pf[f'p_{k}']=probs[test,k]
            pf.to_csv(out/f'predictions_{mode}_seed{seed}.csv',index=False)
            print(f'{mode} seed={seed}: val F1={val_score:.4f}; teste F1={run["test"]["f1_macro"]:.4f}',flush=True)
            save_json(out/'results_partial.json',results)
    # A semente primária é predefinida; as demais medem sensibilidade da cabeça.
    primary=args.seeds[0]
    results['paired_comparison']=paired_bootstrap(frame.loc[test,'label'].to_numpy(),predictions[('baseline',primary)],predictions[('clahe',primary)],n=args.bootstrap,seed=args.bootstrap_seed)
    selected=max([r for r in results['runs'] if r['seed']==primary],key=lambda r:r['val_f1_macro'])
    results['selected_by_validation']={'mode':selected['mode'],'seed':primary,'reason':'maior F1 macro de validação na semente primária predefinida'}
    results['duration_seconds']=time.time()-start
    save_json(out/'results.json',results)
    print(f'Experimento concluído em {results["duration_seconds"]:.0f}s',flush=True)

if __name__=='__main__':
    main()
