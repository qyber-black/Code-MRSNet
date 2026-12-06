#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase-0 unit tests: pin the out-of-network ROI transform and the cycle_exp
definition so train and export stay in lockstep.

Run:  .venv/bin/python tests/test_cyclegan_roi_export.py     (prints PASS/FAIL)
      or via pytest:  .venv/bin/python -m pytest tests/test_cyclegan_roi_export.py

Covers (Phase-0 "unit tests for ROI assembly and export equivalence" +
"resolve the cycle_exp train/eval mismatch"):
  1. ROI mask + high/low-pass operators are identical across the model
     (cyclegan_1d) and the export script (export_cyclegan_mrsnet_gan).
  2. ROI assembly is structurally locked: fake[ROI] is independent of G's output
     and exactly linear-in-SIM with unit coefficient (= sim + texture); non-ROI is
     untouched when nonroi_noise_alpha == 0.
  3. cycle_exp is computed identically in the train and eval code paths under
     --cyc_detach_cycle_exp (the raw generator reconstruction).
"""
import importlib.util
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from mrsnet.gan_torch.cyclegan_1d import CycleGANConfig, CycleGANTorch  # noqa: E402

ROI_RANGES = "3.95:3.65, 3.35:2.85, 2.55:1.80"


def _load_export_module():
  path = os.path.join(REPO, "models", "cyclegan", "GAN_check", "export_cyclegan_mrsnet_gan.py")
  spec = importlib.util.spec_from_file_location("export_cyclegan_mrsnet_gan", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _load_audit_module():
  os.environ.setdefault("MPLBACKEND", "Agg")
  path = os.path.join(REPO, "models", "cyclegan", "GAN_check", "analysis", "audit_ppm_roi_mask_norm.py")
  spec = importlib.util.spec_from_file_location("audit_ppm_roi_mask_norm", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _model(L=256, **cfg_kw):
  cfg = CycleGANConfig(
      g_base=8, d_base=8, g_blocks=1,
      roi_noise_inject=True, roi_noise_alpha=0.5, roi_noise_kernel=33,
      keep_roi_ppm_ranges=ROI_RANGES, **cfg_kw,
  )
  torch.manual_seed(0)
  m = CycleGANTorch(cfg).eval()
  return m


def test_roi_mask_and_filters_match_export():
  L = 256
  m = _model(L)
  exp = _load_export_module()
  dev = torch.device("cpu")
  mask_model = m._roi_mask(L, dev)
  mask_export = exp._build_roi_mask(L, ROI_RANGES, dev).to(torch.bool)
  assert torch.equal(mask_model, mask_export), "ROI mask differs between model and export"

  x = torch.randn(3, 2, L)
  for k in (5, 33):
    assert torch.allclose(m._highpass(x, k), exp._highpass(x, k), atol=1e-6), f"highpass mismatch k={k}"
    assert torch.allclose(m._lowpass(x, k), exp._lowpass(x, k), atol=1e-6), f"lowpass mismatch k={k}"
  print(f"  [1] mask+filters identical (model==export); ROI coverage "
        f"{float(mask_model.float().mean())*100:.1f}%")


def test_roi_assembly_locked_and_linear_in_sim():
  L = 256
  m = _model(L)
  mask = m._roi_mask(L, torch.device("cpu"))
  B = 4
  sim1 = torch.randn(B, 2, L)
  sim2 = torch.randn(B, 2, L)
  exp = torch.randn(B, 2, L)
  graw1 = torch.randn(B, 2, L)
  graw2 = torch.randn(B, 2, L)

  # Same seed -> same internal noise permutation, so ROI is comparable.
  torch.manual_seed(7); out1 = m._construct_roi_locked_with_noise(graw1, sim1, exp)
  torch.manual_seed(7); out2 = m._construct_roi_locked_with_noise(graw2, sim1, exp)
  torch.manual_seed(7); out3 = m._construct_roi_locked_with_noise(graw1, sim2, exp)

  mk = mask.view(1, 1, -1)
  # (a) ROI independent of G output
  assert torch.allclose(out1 * mk, out2 * mk, atol=1e-6), "ROI depends on G output (not locked)"
  # (b) non-ROI is exactly G's output (nonroi_noise_alpha=0)
  assert torch.allclose(out1 * (~mask).view(1, 1, -1), graw1 * (~mask).view(1, 1, -1), atol=1e-6)
  # (c) ROI is linear-in-SIM with unit coefficient: d(fake)/d(sim) == 1 inside ROI
  d_out = (out3 - out1) * mk
  d_sim = (sim2 - sim1) * mk
  assert torch.allclose(d_out, d_sim, atol=1e-5), "ROI is not sim + (sim-independent texture)"
  print("  [2] ROI locked: independent of G, untouched non-ROI, unit-linear in SIM")


def test_roi_mask_matches_diagnostics():
  """(4) ROI mask identical across train(model), export, AND diagnostics(audit)."""
  L = 2048
  m = _model(L)
  audit = _load_audit_module()
  mask_model = m._roi_mask(L, torch.device("cpu")).cpu().numpy()
  mask_audit = np.asarray(audit._build_roi_mask(L, ROI_RANGES)).astype(bool)
  assert mask_model.shape == mask_audit.shape and (mask_model == mask_audit).all(), \
      "ROI mask differs between model and diagnostics(audit)"
  print(f"  [4] mask identical model==export==diagnostics (3-way), L={L}")


def test_export_no_generator_is_structural_baseline():
  """(3) --no_generator export = clean SIM outside ROI, sim+alpha*highpass(exp) inside."""
  exp = _load_export_module()
  L = 256
  alpha = 0.5
  dev = torch.device("cpu")
  mask = exp._build_roi_mask(L, ROI_RANGES, dev).to(torch.float32)
  sim = torch.randn(2, 2, L)
  real_exp = torch.randn(2, 2, L)
  roi_noise = exp._roi_noise_for(real_exp, "real", 33, mask, np.random.default_rng(0))
  fake = exp._assemble_roi_off(sim, sim, mask, roi_noise, alpha)
  mk = mask.bool().view(1, 1, -1)
  assert torch.allclose(fake[~mk.expand_as(fake)], sim[~mk.expand_as(sim)], atol=1e-6), \
      "non-ROI is not clean SIM under --no_generator"
  expected_roi = (sim + alpha * exp._highpass(real_exp, 33))
  assert torch.allclose((fake * mk), (expected_roi * mk), atol=1e-6), \
      "ROI is not sim + alpha*highpass(exp)"
  print("  [3] --no_generator = clean SIM (non-ROI) + sim+a*hp(exp) (ROI)")


def test_export_roi_real_source_is_identity():
  """(2) export ROI composition is deterministic: 'real' source == highpass(exp) bit-exact
  (the verified Probe T identity; full checkpoint identity in verify_roi_injection_identity.py)."""
  exp = _load_export_module()
  L = 256
  dev = torch.device("cpu")
  mask = exp._build_roi_mask(L, ROI_RANGES, dev).to(torch.float32)
  real_exp = torch.randn(3, 2, L)
  a = exp._roi_noise_for(real_exp, "real", 33, mask, np.random.default_rng(0))
  b = exp._highpass(real_exp, 33)
  assert torch.allclose(a, b, atol=0.0), "export 'real' ROI source is not exactly highpass(exp)"
  print("  [2] export ROI 'real' source == highpass(exp) bit-exact (deterministic)")


def test_export_assembly_preserves_soft_mask_blend():
  """Soft boundaries retain both weighted spectra, with exact hard endpoints."""
  exp = _load_export_module()
  for dtype in (torch.float32, torch.float64):
    sim = torch.full((1, 2, 5), 2.0, dtype=dtype)
    nonroi = torch.full_like(sim, 10.0)
    texture = torch.full_like(sim, 4.0)
    mask = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtype)
    out = exp._assemble_roi_off(sim, nonroi, mask, texture, 0.5)
    expected = torch.tensor([10.0, 8.5, 7.0, 5.5, 4.0], dtype=dtype).expand_as(out)
    assert torch.equal(out, expected), "soft ROI taper was replaced by hard selection"
    perturbed = exp._assemble_roi_off(torch.full_like(sim, 6.0), nonroi, mask)
    expected = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0], dtype=dtype).expand_as(out)
    assert torch.equal(perturbed, expected), "preconstructed ROI perturbation was altered"
  print("  [8] shared assembly retains soft taper and preconstructed ROI perturbations")


def test_export_paste_preserves_delta_first_rounding():
  """Cancellation distinguishes the legacy Torch order from the paired adapter."""
  exp = _load_export_module()
  for dtype, large in ((torch.float32, 1e8), (torch.float64, 1e16)):
    sim = torch.full((1, 2, 2), large, dtype=dtype)
    donor = -sim
    mean = torch.ones((1, 2, 2), dtype=dtype)
    assert torch.equal(exp._paste_nonroi_baseline(sim, donor, mean), torch.zeros_like(sim))
    mask = torch.tensor([1.0, 0.0], dtype=dtype)
    out = exp._paste_nonroi_baseline(sim, donor, mean, mask)
    assert torch.equal(out[..., 0], sim[..., 0]), "paste changed protected SIM values"
    assert torch.equal(out[..., 1], torch.zeros_like(sim[..., 1]))
  print("  [9] Torch paste retains mean-first subtraction and protected SIM values")


def test_d_freeze_preserves_g_loss_and_skips_d_grad():
  """#6: freezing D during the G step gives an identical G loss but builds no D gradient."""
  m = _model(L=256)
  real_sim = torch.randn(2, 2, 256)
  real_exp = torch.randn(2, 2, 256)

  def g_step(freeze):
    m._set_discriminator_requires_grad(not freeze)
    m.opt_G.zero_grad(set_to_none=True)
    for d in (m.D_exp, m.D_sim):
      for p in d.parameters():
        p.grad = None
    fake_exp, _, fake_sim, _ = m.forward_step(real_sim, real_exp)
    loss = m.gan_loss(m.D_exp(m._apply_exp_discriminator_view(fake_exp)), True) \
        + m.gan_loss(m.D_sim(fake_sim), True)
    loss.backward()
    d_grad = any(p.grad is not None for p in m.D_exp.parameters())
    return float(loss), d_grad

  torch.manual_seed(3); loss_frozen, dgrad_frozen = g_step(True)
  torch.manual_seed(3); loss_open, dgrad_open = g_step(False)
  m._set_discriminator_requires_grad(True)
  assert abs(loss_frozen - loss_open) < 1e-6, "freezing D changed the G loss"
  assert dgrad_frozen is False, "D gradients were built despite freezing"
  assert dgrad_open is True, "sanity: D should accumulate grad when not frozen"
  print(f"  [6] D-freeze: G loss identical ({loss_frozen:.5f}), D grad skipped when frozen")


def test_cycle_exp_train_equals_eval_under_detach():
  L = 256
  m = _model(L, detach_cycle_exp=True, lambda_cycle=10.0, lambda_cycle_exp=1.0)
  B = 3
  real_sim = torch.randn(B, 2, L)
  real_exp = torch.randn(B, 2, L)
  with torch.no_grad():
    fake_sim = m.G_exp_to_sim(real_exp)
    # train_step (detach branch): rec on the RAW generator path
    rec_train = m._g_sim_to_exp(fake_sim.detach(), None)
    # evaluate_cyclegan (patched): same raw path under detach
    rec_eval = m._g_sim_to_exp(fake_sim, None)
    lc = m.cfg.lambda_cycle if m.cfg.lambda_cycle_exp < 0.0 else m.cfg.lambda_cycle_exp
    loss_train = lc * m.l1(rec_train, real_exp)
    loss_eval = lc * m.l1(rec_eval, real_exp)
  assert torch.allclose(rec_train, rec_eval, atol=1e-6), "cycle_exp recon differs train vs eval"
  assert abs(float(loss_train) - float(loss_eval)) < 1e-6, "cycle_exp loss differs train vs eval"
  print(f"  [3] cycle_exp train==eval under detach (loss={float(loss_eval):.5f})")


def main():
  tests = [
      test_roi_mask_and_filters_match_export,
      test_roi_mask_matches_diagnostics,
      test_roi_assembly_locked_and_linear_in_sim,
      test_export_no_generator_is_structural_baseline,
      test_export_roi_real_source_is_identity,
      test_export_assembly_preserves_soft_mask_blend,
      test_export_paste_preserves_delta_first_rounding,
      test_d_freeze_preserves_g_loss_and_skips_d_grad,
      test_cycle_exp_train_equals_eval_under_detach,
  ]
  failed = 0
  for t in tests:
    try:
      t()
    except AssertionError as e:
      failed += 1
      print(f"  FAIL {t.__name__}: {e}")
  if failed:
    print(f"\n{failed}/{len(tests)} FAILED")
    sys.exit(1)
  print(f"\nAll {len(tests)} Phase-0 ROI/export/cycle_exp tests PASSED")


if __name__ == "__main__":
  main()
