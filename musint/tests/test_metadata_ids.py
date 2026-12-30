import tempfile
import unittest
from pathlib import Path

import pandas as pd

from musint.utils.metadata_utils import concatenate_mint_metadata


class MetadataTest(unittest.TestCase):
    def test_numeric_identifiers_survive_first_load_and_cache(self):
        rows = [
            {
                "subject": key,
                "sequence": key,
                "data_path": f"data/{key}/{key}",
                "height_cm": 176,
                "weight_kg": 62,
                "babel_sid": 42,
                "amass_dur": 2,
                "analysed_dur": 2,
                "analysed_%": 100,
            }
            for key in ("001", "1")
        ]
        with tempfile.TemporaryDirectory() as directory:
            pd.DataFrame(rows).to_csv(Path(directory) / "samples.csv", index=False)
            for _ in range(2):
                result = concatenate_mint_metadata(directory)
                for column in ("subject", "sequence"):
                    self.assertEqual(result[column].tolist(), ["001", "1"])
                self.assertEqual(result["babel_sid"].iloc[0], 42)
