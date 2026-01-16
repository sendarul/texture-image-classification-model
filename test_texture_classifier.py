import unittest
import subprocess
import os
import sys
from texture_classifier import get_device

class TestTextureClassifier(unittest.TestCase):

    def test_device_detection(self):
        """Test that get_device returns a valid device string."""
        device = get_device()
        self.assertIn(device, ["cuda", "cpu"])

    def test_help_command(self):
        """Test that the script runs and displays help."""
        result = subprocess.run(
            [sys.executable, "texture_classifier.py", "--help"],
            capture_output=True,
            text=True
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout)

    def test_train_arg_parsing(self):
        """Test that the train command argument parsing works (dry-run help check)."""
        result = subprocess.run(
            [sys.executable, "texture_classifier.py", "train", "--help"],
            capture_output=True,
            text=True
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--epochs", result.stdout)

    def test_predict_missing_args(self):
        """Test that predict command fails without an image."""
        result = subprocess.run(
            [sys.executable, "texture_classifier.py", "predict"],
            capture_output=True,
            text=True
        )
        self.assertNotEqual(result.returncode, 0)

if __name__ == "__main__":
    unittest.main()
