import unittest
import numpy as np
import torch
from regenie_tensor import run, demo, ridge, GRID


class Tests(unittest.TestCase):
    """Check ridge solves, extreme tails, adjusted single-marker tests and CUDA parity."""
    def test_ridge(self):
        g, _, y, _ = demo(100, 15)
        x = g.astype(float)
        ref = np.column_stack([np.linalg.solve(x.T@x + len(x)*a*np.eye(x.shape[1]), x.T@y)
                               for a in GRID])
        np.testing.assert_allclose(ridge(torch.tensor(x), torch.tensor(y)), ref, atol=1e-11)

    def test_tail(self):
        g, chrom, y, cov = demo(2000, 16)
        r = run(g, chrom, 20*g[:, 7]+y, cov)
        self.assertTrue(320 < r["neg_log10_p"][7] < np.inf)

    def test_regression(self):
        g, chrom, y, cov = demo(160, 37)
        g[:, 0] = 1
        g[:4, 7] = np.nan
        g[:, 1] = np.nan
        r = run(g, chrom, y, cov, block=6)
        self.assertTrue(np.isnan(r["p"][:2]).all())
        for j in range(2, g.shape[1]):
            x = g[:, j].astype(float)
            x[np.isnan(x)] = np.nanmean(x)
            design = np.column_stack((np.ones(len(x)), cov, x))
            target = y - r["loco"][r["loco_chrom"] == chrom[j]][0]
            coef, rss, _, _ = np.linalg.lstsq(design, target, rcond=None)
            se = np.sqrt(np.linalg.inv(design.T@design)[-1,-1]*rss[0]/(len(x)-design.shape[1]))
            np.testing.assert_allclose([r["beta"][j], r["se"][j]], [coef[-1], se], atol=1e-10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu(self):
        data = demo()
        cpu = run(*data, block=48)
        gpu = run(*data, device="cuda", block=48)
        print(torch.cuda.get_device_name(), "max absolute differences")
        for key in ("loco", "cv_mse", "penalty", "beta", "se", "p", "neg_log10_p"):
            print(key, np.max(np.abs(cpu[key]-gpu[key])))
            np.testing.assert_allclose(cpu[key], gpu[key], atol=1e-10, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()

