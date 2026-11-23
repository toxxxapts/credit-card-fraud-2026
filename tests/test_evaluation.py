import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import resolve_data_dir, validate_frames
from src.features import clean_for_catboost, prepare_model_frames
from src.metrics import evaluate_threshold, find_lowest_cost_threshold
from src.modeling import make_model
from src.reference_benchmark import temporal_split
from src.train import make_submission


class EvaluationTests(unittest.TestCase):
    def test_validation_medians_do_not_enter_training(self):
        x=pd.DataFrame({'amount':[1.0,3.0,np.nan,5.0]})
        model=make_model(x,'logistic')
        model.fit(x,[0,0,1,1])
        median=model.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_[0]
        self.assertEqual(median,3.0)
        p=model.predict_proba(pd.DataFrame({'amount':[1e15,np.nan]}))
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(model.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_[0],3.0)

    def test_catboost_conversion_does_not_impute_globally(self):
        a,b=clean_for_catboost(pd.DataFrame({'a':[1.0,np.nan]}),pd.DataFrame({'a':[1e6,np.nan]}),[])
        self.assertTrue(np.isnan(a.a.iloc[1]))
        self.assertTrue(np.isnan(b.a.iloc[1]))

    def test_submission_uses_ids(self):
        sample=pd.DataFrame({'id':[12,11],'is_fraud':[0,0]})
        out=make_submission(pd.Series([11,12]),[.2,.9],sample)
        self.assertEqual(out.is_fraud.tolist(),[.9,.2])

    def test_submission_rejects_missing_ids(self):
        with self.assertRaises(ValueError):
            make_submission(pd.Series([11,12]),[.2,.9],pd.DataFrame({'id':[12,13]}))

    def test_rejects_nonbinary_target(self):
        train=pd.DataFrame({'id':[1,2,3],'x':[1,2,3],'is_fraud':[0,.5,1]})
        with self.assertRaises(ValueError):
            validate_frames(train,pd.DataFrame({'id':[4],'x':[4]}))

    def test_rejects_overlapping_train_test_ids(self):
        with self.assertRaises(ValueError):
            validate_frames(pd.DataFrame({'id':[1,2],'x':[1,2],'is_fraud':[0,1]}),pd.DataFrame({'id':[2],'x':[3]}))

    def test_explicit_data_path_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                resolve_data_dir(Path(folder)/'does-not-exist')

    def test_exact_threshold_matches_bruteforce_with_ties(self):
        y=np.array([0,1,0,1,1,0])
        p=np.array([.1,.8,.8,.5,.5,1.0])
        found=find_lowest_cost_threshold(y,p,3,1)
        candidates=np.r_[np.nextafter(p.max(),np.inf),np.unique(p)]
        expected=min(evaluate_threshold(y,p,t,3,1).total_cost for t in candidates)
        self.assertEqual(found.total_cost,expected)

    def test_all_negative_policy_is_included(self):
        r=find_lowest_cost_threshold([0,1],[1.0,1.0],1,10)
        self.assertGreater(r.threshold,1.0)
        self.assertEqual(r.false_positives,0)
        self.assertEqual(r.false_negatives,1)

    def test_invalid_scores_rejected(self):
        for score in [np.nan,1.1,-.2]:
            with self.assertRaises(ValueError):
                find_lowest_cost_threshold([0,1],[.2,score])

    def test_temporal_ties_do_not_cross_partitions(self):
        d=pd.DataFrame({'Time':np.repeat(np.arange(100),2),'Class':np.tile([0,1],100)})
        parts,_=temporal_split(d)
        self.assertLess(parts[0].Time.max(),parts[1].Time.min())
        self.assertLess(parts[1].Time.max(),parts[2].Time.min())
        self.assertEqual(sum(map(len,parts)),len(d))

    def test_feature_schema_not_silently_filled(self):
        train=pd.DataFrame({'id':[1,2],'x':[1,2],'is_fraud':[0,1]})
        with self.assertRaises(ValueError):
            prepare_model_frames(train,pd.DataFrame({'id':[3],'other':[4]}))

    def test_prior_feature_checks(self):
        from test_features import test_engineering_creates_expected_features, test_prepare_model_frames_removes_id_and_target
        test_engineering_creates_expected_features()
        test_prepare_model_frames_removes_id_and_target()


if __name__ == '__main__':
    unittest.main()
