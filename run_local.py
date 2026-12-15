"""Usa bibliotecas locais sem modificar o Python já instalado."""
from pathlib import Path
import runpy
import sys

runtime = Path(__file__).resolve().parent / '.runtime'
if runtime.is_dir():
    sys.path.append(str(runtime))
if len(sys.argv) < 2:
    raise SystemExit('Uso: python run_local.py prepare|train|report|predict|pipeline [argumentos]')
command = sys.argv.pop(1)
if command not in {'prepare', 'train', 'report', 'predict', 'pipeline'}:
    raise SystemExit(f'Comando inválido: {command}')
runpy.run_module(f'src.{command}', run_name='__main__')
