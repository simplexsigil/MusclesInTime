import unittest
from unittest.mock import Mock, patch

import pandas as pd

from musint.datasets import mint_dataset


class TestHumanML3DIndex(unittest.TestCase):
    def setUp(self):
        mint_dataset._humanml3d_index.cache_clear()
        self.addCleanup(mint_dataset._humanml3d_index.cache_clear)
        self.sample = mint_dataset.MintData.__new__(mint_dataset.MintData)
        self.sample.humanml3d_source_path = "./pose_data/Test/s1/walk.npy"
        self.dataset = mint_dataset.MintDataset.__new__(mint_dataset.MintDataset)
        self.dataset.by_subject_and_sequence = Mock(return_value=self.sample)

    def test_one_read_for_multiple_clips_and_mirrors(self):
        path = self.sample.humanml3d_source_path
        index = pd.DataFrame(
            {
                "source_path": [path, "./pose_data/Test/s2/run.npy", path],
                "new_name": ["000002.npy", "000003.npy", "000001.npy"],
                "start_frame": [20, 40, 60],
                "end_frame": [40, 60, 80],
            }
        )
        with patch.object(pd, "read_csv", return_value=index) as read:
            names = self.sample.get_humanml3d_names()
            self.assertEqual(list(names), ["000002.npy", "000001.npy"])
            names[0] = "changed"
            self.assertEqual(self.sample.get_humanml3d_names()[0], "000002.npy")
            self.assertEqual(
                self.dataset.by_humanml3d_name("M000001.npy"), (self.sample, (60, 80))
            )
            self.dataset.by_subject_and_sequence.assert_called_with("s1", "walk")
            self.assertEqual(
                self.dataset.by_humanml3d_name("000002", as_time=True),
                (self.sample, (1.0, 2.0)),
            )
            self.sample.humanml3d_source_path = "missing"
            self.assertEqual(len(self.sample.get_humanml3d_names()), 0)
            with self.assertRaisesRegex(ValueError, "missing.npy"):
                self.dataset.by_humanml3d_name("missing")
            read.assert_called_once()
