# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest

import numpy as np
import torch

from models.off_guided_on.diff_preserving import (
    DiffPreservingConfig,
    DiffPreservingOffGuidedOnGAN,
    source_diff_in_reference_off_scale,
)


class SourceDiffScalingTest(unittest.TestCase):
  def test_recovers_same_row_diff_in_reference_scale(self):
    rng = np.random.default_rng(11)
    source = rng.normal(size=(5, 2, 2, 64)).astype(np.float32)
    ratio = np.array([0.5, 0.75, 0.9, 1.1, 1.25], dtype=np.float32)
    reference = rng.normal(size=source.shape).astype(np.float32)
    reference[:, 1] = ratio[:, None, None] * source[:, 1]

    diff, recovered, error = source_diff_in_reference_off_scale(source, reference)

    expected = ratio[:, None, None] * (source[:, 1] - source[:, 0])
    np.testing.assert_allclose(diff, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(recovered, ratio, rtol=2e-6, atol=2e-6)
    self.assertLessEqual(error, 2e-6)

  def test_rejects_unpaired_on_lanes(self):
    rng = np.random.default_rng(12)
    source = rng.normal(size=(2, 2, 2, 64)).astype(np.float32)
    reference = source.copy()
    reference[:, 1] += rng.normal(size=(2, 2, 64)).astype(np.float32) * 0.1
    with self.assertRaisesRegex(ValueError, "not the same spectrum"):
      source_diff_in_reference_off_scale(source, reference)


class DiffPreservingModelTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(13)
    self.cfg = DiffPreservingConfig(
        spectral_length=64,
        latent_dim=4,
        g_base=4,
        d_base=4,
        g_blocks=1,
        residual_scale=0.05,
        roi_residual_scale=0.0,
        lowpass_kernel=5,
    )
    self.mask = torch.zeros(64, dtype=torch.bool)
    self.mask[16:32] = True
    self.model = DiffPreservingOffGuidedOnGAN(self.cfg, self.mask)

  def test_generation_keeps_off_anchor_and_roi_diff_exact(self):
    off = torch.randn(3, 2, 64)
    base_diff = torch.randn(3, 2, 64) * 0.05
    z = torch.randn(3, 4)

    on, diff, residual = self.model.generate(off, base_diff, z)

    torch.testing.assert_close(on - off, diff, rtol=0, atol=2e-7)
    torch.testing.assert_close(
        diff[..., self.mask], base_diff[..., self.mask], rtol=0, atol=0
    )
    torch.testing.assert_close(
        residual[..., self.mask],
        torch.zeros_like(residual[..., self.mask]),
        rtol=0,
        atol=0,
    )
    self.assertLessEqual(
        float(residual.detach().abs().max()), self.cfg.residual_scale
    )

  def test_train_step_is_finite_and_updates_generator(self):
    sim_off = torch.randn(2, 2, 64) * 0.1
    sim_base_diff = torch.randn(2, 2, 64) * 0.05
    exp_off = torch.randn(2, 2, 64) * 0.1
    exp_on = exp_off + torch.randn(2, 2, 64) * 0.05
    z_sim = torch.randn(2, 4)
    z_exp = torch.randn(2, 4)
    before = next(self.model.G_residual.parameters()).detach().clone()

    losses = self.model.train_step(
        sim_off, sim_base_diff, exp_off, exp_on, z_sim, z_exp
    )

    after = next(self.model.G_residual.parameters()).detach()
    self.assertTrue(all(np.isfinite(value) for value in losses.values()))
    self.assertFalse(torch.equal(before, after))

  def test_checkpoint_roundtrip_preserves_generation(self):
    off = torch.randn(2, 2, 64)
    base_diff = torch.randn(2, 2, 64) * 0.05
    z = torch.randn(2, 4)
    self.model.eval()
    with torch.no_grad():
      expected = self.model.generate(off, base_diff, z)[0]
    restored = DiffPreservingOffGuidedOnGAN.from_checkpoint(
        self.model.checkpoint(3, {"G_total": [1.0]}), torch.device("cpu")
    )
    restored.eval()
    with torch.no_grad():
      actual = restored.generate(off, base_diff, z)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
  unittest.main()
