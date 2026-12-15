"""Verificações de dados reais e isolamento experimental; não treinam modelos."""
import json
import unittest
import numpy as np
import pandas as pd
from src.common import ROOT, preprocess

class ProtocolTests(unittest.TestCase):
    def test_geometry_and_contrast(self):
        gray=np.tile(np.arange(80,dtype=np.uint8),(120,1))
        a=preprocess(gray,'baseline',160)
        b=preprocess(gray,'clahe',160)
        self.assertEqual(a.shape,(160,160))
        self.assertEqual(a.dtype,np.uint8)
        self.assertEqual(b.shape,a.shape)
        self.assertTrue(np.all(a[:,:26]==0))
        self.assertFalse(np.array_equal(a,b))

    def test_manifest_has_no_group_leakage(self):
        path=ROOT/'data/processed/manifest.csv'
        if not path.exists():
            self.skipTest('Preparação ainda não executada')
        df=pd.read_csv(path,dtype={'sample_id':str})
        self.assertFalse(df.sample_id.duplicated().any())
        self.assertEqual(df.groupby('group_id').split.nunique().max(),1)
        self.assertEqual(df.groupby('pixel_hash').split.nunique().max(),1)
        self.assertEqual(set(df.split),{'train','val','test'})
        for _,sub in df.groupby('split'):
            self.assertEqual(set(sub.label),{0,1,2,3})
        for mode in ['baseline','clahe']:
            arr=np.load(ROOT/f'data/processed/images_{mode}.npy',mmap_mode='r')
            self.assertEqual(len(arr),len(df))

    def test_reported_metrics_match_predictions(self):
        path=ROOT/'outputs/results.json'
        if not path.exists():
            self.skipTest('Treinamento ainda não executado')
        from sklearn.metrics import f1_score,confusion_matrix
        results=json.loads(path.read_text(encoding='utf-8'))
        manifest=pd.read_csv(ROOT/'data/processed/manifest.csv',dtype={'sample_id':str})
        expected=set(manifest.loc[manifest.split.eq('test'),'sample_id'])
        for run in results['runs']:
            pf=pd.read_csv(ROOT/f'outputs/predictions_{run["mode"]}_seed{run["seed"]}.csv',dtype={'sample_id':str})
            self.assertEqual(set(pf.sample_id),expected)
            self.assertAlmostEqual(f1_score(pf.label,pf.prediction,labels=range(4),average='macro'),run['test']['f1_macro'])
            self.assertEqual(confusion_matrix(pf.label,pf.prediction,labels=range(4)).tolist(),run['test']['confusion_matrix'])
            self.assertTrue(np.allclose(pf[[f'p_{k}' for k in range(4)]].sum(axis=1),1,atol=1e-5))

if __name__=='__main__':
    unittest.main()
