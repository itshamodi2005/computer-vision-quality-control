import unittest
import numpy as np
from vision import CLASSES, sample, features, train, inspect, candidate_map, dataset

class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.evaluation = train()
    def test_reproducibility(self):
        np.testing.assert_array_equal(np.asarray(sample("Scratch",5)),np.asarray(sample("Scratch",5)))
    def test_features(self):
        for kind in CLASSES:
            self.assertTrue(np.isfinite(features(sample(kind,123))).all())
            self.assertEqual(candidate_map(sample(kind,123)).size,(96,96))
    def test_scores(self):
        scores=inspect(self.model,sample("Pit",12345))
        self.assertEqual(set(scores),set(CLASSES))
        self.assertAlmostEqual(sum(scores.values()),1)
    def test_holdout(self):
        self.assertEqual(self.evaluation["matrix"].sum(),150)
        self.assertGreater(self.evaluation["report"]["macro avg"]["f1-score"],self.evaluation["baseline"])
    def test_independent_seeds(self):
        a,_=dataset(2,42)
        b,_=dataset(2,2026)
        self.assertFalse(np.array_equal(a,b))
