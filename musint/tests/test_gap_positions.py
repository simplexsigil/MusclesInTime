import unittest

import pandas as pd

from musint.datasets.mint_dataset import MintData


class GapPositionsTest(unittest.TestCase):
    def test_gap_endpoints_do_not_require_exact_float_lookup(self):
        sample = MintData.__new__(MintData)
        sample.fps = 50.
        times = [0., .02, .06000000000000001, .08, .12000000000000001]
        sample.muscle_activations = pd.DataFrame(index=times)
        self.assertEqual(sample.get_gaps(), [(.02, times[2]), (.08, times[4])])
        self.assertEqual(sample.get_gaps(as_frame=True, target_fps=50.), [(1, 3), (4, 6)])

    def test_continuous_data_has_no_gaps(self):
        sample = MintData.__new__(MintData)
        sample.fps = 50.
        sample.muscle_activations = pd.DataFrame(index=[0., .02, .04])
        self.assertEqual(sample.get_gaps(), [])
