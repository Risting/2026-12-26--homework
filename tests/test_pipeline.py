"""Run from code/ with PYTHONPATH=src python -m unittest discover -s tests -v."""

import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from kcl_mri.infer import pixel_transforms, predict, prepare_low, restore
from kcl_mri.metrics import subject_metrics
from kcl_mri.models import PatchGAN, UNet
from kcl_mri.training import train
from kcl_mri.training.losses import StructuralLoss


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_frozen_subject_split(self):
        split = train.get_split()
        groups = [split[s] for s in ("train", "val", "test")]
        self.assertEqual([len(s) for s in groups], [16, 3, 4])
        actual = sum(groups, [])
        self.assertEqual(len(set(actual)), 23)
        expected = sorted(actual)
        np.random.default_rng(42).shuffle(expected)
        self.assertEqual(actual, expected)

    def test_shared_augmentations(self):
        tensor = torch.rand(5, 1, 64, 64)
        paired = torch.cat((tensor, tensor.clone(), (tensor > .5).float()), dim=1)
        with patch.object(train, "DEVICE", torch.device("cpu")):
            a = list(train.batches(paired, 1, "A"))
            c = list(train.batches(paired, 1, "C"))
        self.assertEqual(sum(len(b[0]) for b in a), 5)
        for (x, y, mask), other in zip(a, c):
            torch.testing.assert_close(x, y)
            torch.testing.assert_close(x, other[0])
            self.assertTrue(((mask == 0) | (mask == 1)).all())

    def test_model_contract_and_restore(self):
        torch.manual_seed(42)
        model = UNet().eval()
        disc = PatchGAN().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 54_408_385)
        self.assertEqual(sum(p.numel() for p in disc.parameters()), 2_764_609)
        x = np.random.default_rng(12).random((1, 256, 256)).astype("f")
        pred = predict(model, x, "cpu")
        self.assertEqual(pred.shape, x.shape)
        self.assertTrue(0 <= pred.min() <= pred.max() <= 1)
        with torch.no_grad():
            score = disc(torch.from_numpy(x[:, None]), torch.from_numpy(pred[:, None]))
        self.assertEqual(tuple(score.shape), (1, 1, 30, 30))
        buffer = io.BytesIO()
        torch.save(dict(model=model.state_dict(), stage="A", epoch=12), buffer)
        del model
        buffer.seek(0)
        reloaded, stage, epoch = restore(buffer, "cpu")
        self.assertEqual((stage, epoch), ("A", 12))
        np.testing.assert_allclose(predict(reloaded, x, "cpu"), pred, atol=1e-6)

    def test_roi_metrics_and_empty_mask(self):
        target = np.random.default_rng(22).random((2, 36, 36)).astype("f")
        mask = np.zeros_like(target, dtype=bool)
        mask[:, 5:-5, 5:-5] = True
        pred = target.copy()
        pred[~mask] = 0
        with patch("torch.cuda.is_available", return_value=False):
            m = subject_metrics(pred, target, mask)
            self.assertAlmostEqual(m["ssim"], 1.0, places=5)
            self.assertEqual(m["mae"], 0.)
            self.assertTrue(np.isinf(m["psnr"]))
            m = subject_metrics(np.zeros_like(target), np.full_like(target, .1), mask)
            self.assertAlmostEqual(m["psnr"], 20.0, places=5)
            self.assertAlmostEqual(m["mae"], .1, places=5)
            with self.assertRaises(ValueError):
                subject_metrics(pred, target, np.zeros_like(mask))

    def test_structure_gradient(self):
        x = torch.rand(2, 1, 32, 32, requires_grad=True)
        loss = StructuralLoss()
        mask = torch.ones_like(x)
        self.assertLess(abs(float(loss(x, x.detach(), mask))), 1e-5)
        loss(x, .75*x.detach(), mask).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0.)

    def test_extension_and_tiebreak(self):
        rows = [dict(epoch=e, ssim=.8, mae=.08, psnr=20.) for e in range(2, 13, 2)]
        rows[-1].update(ssim=.8005, mae=.081)
        self.assertFalse(train.should_extend(rows, 12))
        self.assertEqual(train.select_best(rows)["epoch"], 2)
        rows[-1].update(ssim=.802)
        self.assertTrue(train.should_extend(rows, 12))
        self.assertEqual(train.select_best(rows)["epoch"], 12)

    def test_display_to_ras(self):
        affine = np.diag([1.6, 1.6, 5., 1.])
        grid = np.diag([1/1.6, 1/1.6, 1., 1.])
        grid[:2, 3] = [-12, -9]
        maps = pixel_transforms(affine, grid, np.array([3, 7]))
        np.testing.assert_allclose(maps[1] @ [21, 15, 1],
                                   affine @ grid @ [21, 240, 7, 1])

    @unittest.skipUnless(os.getenv("KCL_REAL_TEST") == "1", "Set KCL_REAL_TEST=1 with cache")
    def test_real_input_reproduction(self):
        sid = train.get_split()["train"][0]
        root = Path(os.getenv("KCL_ROOT", "../KCL"))
        for seq in ("T1", "T2"):
            with self.subTest(seq=seq):
                low, = (root / sid / "ses-HFC" / "anat").glob(f"*_{seq}w.nii.gz")
                x, meta = prepare_low(low)
                with np.load(train.CACHE / seq / f"{sid}.npz", allow_pickle=False) as paired:
                    np.testing.assert_array_equal(meta["z"], paired["z"])
                    np.testing.assert_allclose(x, paired["x"], atol=1e-6, rtol=0.)


if __name__ == "__main__":
    unittest.main()
