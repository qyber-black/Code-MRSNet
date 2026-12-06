# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest

import torch

from models.off_guided_on.model import OffGuidedOnConfig, OffGuidedOnGAN


class OffGuidedOnModelTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(7)
    self.cfg = OffGuidedOnConfig(
        spectral_length=64,
        latent_dim=4,
        g_base=4,
        d_base=4,
        g_blocks=1,
        lowpass_kernel=5,
    )
    mask = torch.zeros(64, dtype=torch.bool)
    mask[16:32] = True
    self.model = OffGuidedOnGAN(self.cfg, mask)

  def test_generation_keeps_off_as_exact_anchor(self):
    off = torch.randn(3, 2, 64)
    z = torch.randn(3, 4)
    on, diff = self.model.generate(off, z)
    torch.testing.assert_close(on - off, diff, rtol=0, atol=2e-7)
    self.assertEqual(tuple(on.shape), (3, 2, 64))

  def test_train_step_is_finite_and_updates_generator(self):
    sim_off = torch.randn(2, 2, 64) * 0.1
    sim_on = sim_off + torch.randn(2, 2, 64) * 0.05
    exp_off = torch.randn(2, 2, 64) * 0.1
    exp_on = exp_off + torch.randn(2, 2, 64) * 0.05
    z_sim = torch.randn(2, 4)
    z_exp = torch.randn(2, 4)
    before = next(self.model.G_diff.parameters()).detach().clone()
    losses = self.model.train_step(
        sim_off, sim_on, exp_off, exp_on, z_sim, z_exp
    )
    after = next(self.model.G_diff.parameters()).detach()
    self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in losses.values()))
    self.assertFalse(torch.equal(before, after))

  def test_checkpoint_roundtrip_preserves_generation(self):
    off = torch.randn(2, 2, 64)
    z = torch.randn(2, 4)
    self.model.eval()
    with torch.no_grad():
      expected = self.model.generate(off, z)[0]
    restored = OffGuidedOnGAN.from_checkpoint(
        self.model.checkpoint(3, {"G_total": [1.0]}), torch.device("cpu")
    )
    restored.eval()
    with torch.no_grad():
      actual = restored.generate(off, z)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
  unittest.main()
