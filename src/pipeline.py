"""Executa etapas selecionadas do experimento com uma configuração compartilhada."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .common import ROOT
from .config import DEFAULT_CONFIG, load_config

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--steps',nargs='+',choices=['download','prepare','train','report','pdf','test','bundle'],
                   default=['prepare','train','report','pdf'])
    p.add_argument('--zip',type=Path,help='Sobrescreve o caminho do ZIP na etapa de preparação.')
    p.add_argument('--weights',type=Path,help='Pesos oficiais já disponíveis localmente.')
    p.add_argument('--pdf-engine',choices=['auto','tectonic','reportlab'],default='auto')
    args=p.parse_args();load_config(args.config)
    shared=['--config',str(args.config.resolve())]
    env=os.environ.copy();env['PYTHONUTF8']='1'
    for step in args.steps:
        if step in ['prepare','train','report']:
            command=[sys.executable,str(ROOT/'run_local.py'),step,*shared]
            if step=='prepare' and args.zip:command += ['--zip',str(args.zip.resolve())]
            if step=='train' and args.weights:command += ['--weights',str(args.weights.resolve())]
        elif step=='download':command=[sys.executable,str(ROOT/'scripts/download_data.py'),*shared]
        elif step=='pdf':command=[sys.executable,str(ROOT/'scripts/make_pdf.py'),*shared,'--engine',args.pdf_engine]
        elif step=='test':command=[sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v']
        else:command=[sys.executable,str(ROOT/'scripts/build_deliverables.py')]
        print(f'Etapa: {step}',flush=True)
        subprocess.run(command,cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
