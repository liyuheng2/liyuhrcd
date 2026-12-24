"""Exercise each training path on a tiny synthetic dataset with missing views."""
import unittest
from unittest.mock import patch

import torch

import baselines
import experiment


class ComparisonTests(unittest.TestCase):
    def test_five_training_paths_and_masks(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(42)
        mask = torch.tensor([[1., 1.], [1., 0.], [0., 1.]] * 4)
        x = [torch.randn(12, dim, generator=rng) * mask[:, i, None]
             for i, dim in enumerate([6, 9])]
        labels = torch.arange(12).div(4, rounding_mode="floor")
        with patch.object(experiment, "DEV", "cpu"):
            for mode in baselines.MODES:
                with self.subTest(mode=mode):
                    model = baselines.fit((x, mask, labels), mode, 42)
                    self.assertFalse(model.training)
                    with torch.no_grad():
                        p = model(x, mask)[0]
                        altered = [v + 10 * (1 - mask[:, i, None])
                                   for i, v in enumerate(x)]
                        q = model(altered, mask)[0]
                    self.assertEqual(p.shape, (12, 3))
                    self.assertTrue(torch.isfinite(p).all() and (p >= 0).all())
                    torch.testing.assert_close(p.sum(1), torch.ones(12))
                    torch.testing.assert_close(p, q)


if __name__ == "__main__":
    unittest.main()
