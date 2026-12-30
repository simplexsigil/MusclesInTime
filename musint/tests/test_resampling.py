import unittest

import numpy as np
import pandas as pd

from musint.utils.dataframe_utils import trim_mint_dataframe_v2


class NearestFrameTest(unittest.TestCase):
    def test_matches_dense_nearest_lookup(self):
        for index in ([0, .25, .75, 1], [.5], [.25, .25, .75], [1, .75, .25, 0]):
            with self.subTest(index=index):
                data = pd.DataFrame({"activation": np.arange(len(index))}, index=index)
                grid = np.linspace(0, 1, 9)
                # The original implementation breaks ties in input order.
                nearest = np.abs(np.asarray(index)[:, None] - grid).argmin(axis=0)
                expected = data.iloc[nearest]
                actual = trim_mint_dataframe_v2(data, (0, 1), len(grid), as_numpy=False)
                pd.testing.assert_frame_equal(actual, expected)

    def test_window_excludes_closer_samples_outside_it(self):
        data = pd.DataFrame({"activation": [1, 2, 3, 4]}, index=[0, .25, .75, 1])
        actual = trim_mint_dataframe_v2(data, (.01, .99), 3)
        np.testing.assert_array_equal(actual, [[2], [2], [3]])
