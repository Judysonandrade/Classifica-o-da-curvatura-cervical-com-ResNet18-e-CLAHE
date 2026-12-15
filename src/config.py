"""Configuração central, caminhos portáveis e precedência de opções de linha de comando."""
import argparse
import json
from pathlib import Path
from .common import ROOT

DEFAULT_CONFIG = ROOT / 'config/experiment.json'

def load_config(path=None):
    """Lê o experimento. Caminhos relativos são resolvidos em relação ao projeto."""
    path = Path(path or DEFAULT_CONFIG).resolve()
    with path.open(encoding='utf-8') as stream:
        config = json.load(stream)
    for key, value in config.get('paths', {}).items():
        if value is not None:
            candidate = Path(value).expanduser()
            config['paths'][key] = candidate if candidate.is_absolute() else ROOT / candidate
    return config

def parse_arguments(parser, section, argv=None):
    """Aplica JSON como padrão; qualquer argumento explícito tem precedência."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    known, _ = probe.parse_known_args(argv)
    config = load_config(known.config)
    parser.add_argument('--config', type=Path, default=known.config,
                        help='Arquivo JSON do experimento; opções explícitas prevalecem.')
    paths = config.get('paths', {})
    names = {action.dest for action in parser._actions}
    defaults = {k: v for k, v in config.get(section, {}).items() if k in names}
    defaults.update({k: v for k, v in paths.items() if k in names})
    if 'zip' in names:
        defaults['zip'] = paths.get('images_zip')
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    return args, config

def positive(value, name):
    if value <= 0:
        raise ValueError(f'{name} deve ser maior que zero.')
    return value
