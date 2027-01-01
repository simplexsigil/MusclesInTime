import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from musint.datasets.mint_dataset import MintData
from musint.utils.hml3d_utils import humanml3d_utils as motions


class MotionSegmentsTest(unittest.TestCase):
    def check_windows(self, chunks, starts):
        # Each chunk has 70 samples at 50 Hz. Leave one missing chunk between runs.
        ticks = []
        first = 7  # MinT begins at 0.14 s
        for length in chunks:
            ticks.extend(range(first, first + length * 70))
            first += (length + 1) * 70

        sample = MintData.__new__(MintData)
        sample.fps = 50.0
        sample.muscle_activations = pd.DataFrame(index=np.array(ticks) / sample.fps)
        sample.start_time, sample.end_time = sample.muscle_activations.index[[0, -1]]
        sample.has_gap = len(chunks) > 1
        sample.data_path = "demo/demo/s1/walk"
        sample.subdataset_path = "demo/demo"
        sample.subject, sample.sequence = "s1", "walk"

        with tempfile.TemporaryDirectory() as root:
            path = Path(sample.get_humanml3d_source_path(root))
            path.parent.mkdir(parents=True)
            joints = np.zeros((first, 22, 3))
            joints[:, 0, 1] = np.arange(first)
            np.save(path, joints)
            with patch.object(motions, "generate_motion_representation"):
                motions.segment_motions(root, "clips", "clips.csv", [sample])
            output = Path(root) / "val"
            with (output / "clips.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2 * len(starts))
            for i, row in enumerate(rows):
                start = starts[i // 2]
                self.assertEqual(int(row["start_frame"]), start)
                self.assertEqual(int(row["end_frame"]), start + 40)
                clip = np.load(output / "clips" / row["path"])
                np.testing.assert_array_equal(clip[:, 0, 1], np.arange(start, start + 41))

    def test_nonzero_start_and_gap(self):
        self.check_windows([2, 2], [3, 13, 87, 97])

    def test_short_middle_run_preserves_mirror_pairs(self):
        self.check_windows([2, 1, 5], [3, 13] + list(range(143, 243, 10)))

    def test_short_last_run_preserves_earlier_windows(self):
        self.check_windows([2, 1], [3, 13])

    def test_no_gap(self):
        self.check_windows([2], [3, 13])
