import tempfile
import unittest
from pathlib import Path

from fusion.train_wesad_classifier import train_and_save_wesad_classifier


class TestWesadTrainingSafety(unittest.TestCase):
    def test_missing_subject_data_does_not_silently_train_synthetic_model(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory) / "empty_wesad"
            output_path = Path(directory) / "model.pkl"
            data_dir.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "synthetic population-reference"):
                train_and_save_wesad_classifier(
                    data_dir=str(data_dir),
                    output_model_path=str(output_path),
                )
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
