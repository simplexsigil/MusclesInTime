import unittest

import numpy as np
import pandas as pd

from musint.datasets.mint_dataset import MintData


class ActivationResamplingTest(unittest.TestCase):
    def setUp(self):
        self.sample = MintData.__new__(MintData)
        self.sample.muscle_activations = pd.DataFrame(
            {"activation": np.arange(6) / 10}, index=[0.5, 0.52, 0.54, 0.56, 0.58, 0.6]
        )
        self.sample.start_time, self.sample.end_time = 0.5, 0.6

    def test_requested_rate_and_rolling_average(self):
        get = self.sample.get_muscle_activations
        result = get(target_fps=20)
        np.testing.assert_allclose(result.index, [0.5, 0.55, 0.6])
        np.testing.assert_allclose(result["activation"], [0, 0.3, 0.5])
        averaged = get(rolling_average=True, as_numpy=True)
        np.testing.assert_allclose(averaged, [[0], [0.2], [0.4]])

    def test_native_and_fixed_count_modes(self):
        get = self.sample.get_muscle_activations
        source = self.sample.muscle_activations
        pd.testing.assert_frame_equal(get(), source)
        pd.testing.assert_frame_equal(get(target_fps=50), source)
        pd.testing.assert_frame_equal(get(target_fps=20, target_frame_count=2), source.iloc[[0, -1]])

    def test_rate_mode_checks_for_missing_samples(self):
        self.sample.muscle_activations.drop(0.54, inplace=True)
        with self.assertRaisesRegex(ValueError, "gap"):
            self.sample.get_muscle_activations(target_fps=20)

    def test_video_rates_keep_both_aligned_endpoints(self):
        for fps in (30, 60):
            result = self.sample.get_muscle_activations(target_fps=fps)
            frames = np.arange(fps // 2, 3 * fps // 5 + 1)
            np.testing.assert_array_equal(result.index, frames / fps)

    def test_window_outside_recording(self):
        result = self.sample.get_muscle_activations((0, 0.1), target_fps=30, as_numpy=True)
        self.assertEqual(result.shape, (0, 1))
