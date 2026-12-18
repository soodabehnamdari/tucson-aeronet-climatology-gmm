"""Synthetic checks with no research records."""
import unittest
from unittest.mock import patch, DEFAULT
from pathlib import Path
import ast
import numpy as np
import pandas as pd
from scripts import full, split


class Models(unittest.TestCase):
    def test_full_label_alignment(self):
        for flags in ([1, 1], [1, 0, 1]):
            with patch.multiple(full, _read_any=DEFAULT, compute_aod_fmf_550=DEFAULT,
                                _detect_vsd_cols=DEFAULT, plot_fig6=DEFAULT,
                                plot_fig7a_stacked=DEFAULT, plot_fig8_time_of_day=DEFAULT,
                                plot_seasonal_composition=DEFAULT, resolve_factors=DEFAULT,
                                plot_vsd_before_after=DEFAULT) as mocks:
                mocks["_read_any"].return_value = pd.DataFrame({"If_AOD_is_L2": flags})
                mocks["_detect_vsd_cols"].return_value = ([], [])
                mocks["plot_fig6"].return_value = (np.array([2., 1.]), 2)
                mocks["resolve_factors"].return_value = {}
                result = full.main()
                self.assertEqual(result["ClusterPlot"].tolist(), [2, 1])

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
