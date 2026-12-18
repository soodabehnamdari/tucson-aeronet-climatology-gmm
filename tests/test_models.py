"""Synthetic checks with no research records."""
import unittest
from pathlib import Path
import ast
import numpy as np
import pandas as pd
from scripts import full, split


class Models(unittest.TestCase):
    def test_all_scripts_parse(self):
        for source in Path("scripts").glob("*.py"):
            ast.parse(source.read_text(encoding="utf8"))

    def test_fit(self):
        for model, minimum in [(full, 18), (split, 5), (split, 10)]:
            with self.subTest(model=model.__name__, minimum=minimum):
                frame = pd.DataFrame(np.random.default_rng(42).uniform(
                    0.01, 1, size=(81, minimum + 1)))
                frame.iloc[0, :2] = np.nan
                frame.iloc[1, 0] = np.nan
                args = () if model is full else (minimum,)
                x, keep = model._prepare_vsd_matrix(frame, list(frame), *args)
                self.assertFalse(keep[0])
                self.assertTrue(keep[1:].all())
                np.testing.assert_allclose(x.sum(axis=1), 1)
                if model is full:
                    z = model._transform_features(x)
                    select = model._auto_select_k
                else:
                    z, _ = model._prep_features(x)
                    select = model._auto_select_k_bic
                best, scores = select(z)
                self.assertEqual(set(scores), {2, 3, 4})
                self.assertEqual(best["k"], min(scores, key=scores.get))
                np.testing.assert_array_equal(best["labels"], select(z)[0]["labels"])
                self.assertEqual(len(best["labels"]), 80)


if __name__ == "__main__":
    unittest.main()
