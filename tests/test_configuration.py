"""Valida precedência de configuração e integridade de análises adicionais."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.config import DEFAULT_CONFIG, parse_arguments
from src.analysis import bootstrap_differences, load_predictions
from src.common import ROOT

class ConfigurationTests(unittest.TestCase):
    def test_explicit_argument_overrides_json(self):
        parser=argparse.ArgumentParser()
        parser.add_argument('--epochs',type=int,default=1)
        parser.add_argument('--seeds',type=int,nargs='+',default=[1])
        args,_=parse_arguments(parser,'training',['--config',str(DEFAULT_CONFIG),'--epochs','3'])
        self.assertEqual(args.epochs,3)
        self.assertEqual(args.seeds,[42,43,44])

    def test_invalid_probability_rows_are_rejected(self):
        manifest=pd.DataFrame({'sample_id':['0001'],'label':[0],'split':['test']})
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            pd.DataFrame({'sample_id':['0001'],'label':[0],'prediction':[0],
                          'p_0':[.9],'p_1':[.9],'p_2':[0.],'p_3':[0.]}).to_csv(folder/'predictions_baseline_seed42.csv',index=False)
            with self.assertRaisesRegex(ValueError,'Probabilidades inválidas'):
                load_predictions(folder,manifest,'baseline',42)

    def test_reconstructed_interval_matches_experiment(self):
        path=ROOT/'outputs/results.json'
        if not path.exists():self.skipTest('Resultados não disponíveis')
        result=json.loads(path.read_text(encoding='utf-8'))
        seed=result['settings']['seeds'][0]
        a=pd.read_csv(ROOT/f'outputs/predictions_baseline_seed{seed}.csv')
        b=pd.read_csv(ROOT/f'outputs/predictions_clahe_seed{seed}.csv')
        reference=result['paired_comparison']
        values=bootstrap_differences(a.label.to_numpy(),a.prediction.to_numpy(),b.prediction.to_numpy(),reference['n_bootstrap'],reference['seed'])
        self.assertTrue(np.allclose(np.quantile(values,[.025,.975]),reference['ci95'],atol=1e-12))

if __name__=='__main__':unittest.main()
