# SPDX-FileCopyrightText: Copyright (C) 2026 Jiayu Xu, PhD student at Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from mrsnet.gan_torch.cyclegan_1d import GANLoss, NLayerDiscriminator1D, ResnetGenerator1D, _as_cl
from mrsnet.gan_torch.image_pool import ImagePool
from mrsnet.gan_torch.lr_scheduler import build_scheduler

HISTORY_KEYS = [
    'G_total', 'adv_exp', 'q_sup', 'q_cycle', 'physics_sim', 'keep_exp', 'smooth_exp', 'D_exp',
    'lr_G', 'lr_D_exp',
    'val_total', 'val_adv_exp', 'val_q_sup', 'val_q_cycle', 'val_physics_sim', 'val_keep_exp', 'val_smooth_exp',
    'val_pred_concentration_mae', 'val_recon_concentration_mae',
    'best_val_total', 'best_val_recon_concentration_mae',
]


def _per_met_history_keys(metabolite_names: Optional[list[str]]) -> list[str]:
  if not metabolite_names:
    return []
  keys: list[str] = []
  for met in metabolite_names:
    keys.extend([
        f'val_pred_mae_{met}',
        f'val_recon_mae_{met}',
        f'val_pred_bias_{met}',
        f'val_recon_bias_{met}',
    ])
  return keys


def _make_q_activation(name: str) -> nn.Module:
  name = str(name).lower()
  if name == 'hardtanh':
    return nn.Hardtanh(min_val=0.0, max_val=1.0)
  if name == 'sigmoid':
    return nn.Sigmoid()
  raise ValueError("q_activation must be 'hardtanh' or 'sigmoid'")


def _detect_q_activation_from_architecture(base_dir: Path, prefix: str) -> str:
  arch_path = base_dir / 'checkpoints' / f'{prefix}_architecture.txt'
  if not arch_path.exists():
    return 'hardtanh'
  text = arch_path.read_text()
  if 'Hardtanh' in text:
    return 'hardtanh'
  if 'Sigmoid' in text:
    return 'sigmoid'
  return 'hardtanh'


class ConcentrationEncoder1D(nn.Module):
  def __init__(self, in_channels: int, out_features: int, base: int = 64, output_activation: str = 'hardtanh'):
    super().__init__()
    self.output_activation = str(output_activation).lower()
    self.features = nn.Sequential(
        nn.ReflectionPad1d(3),
        nn.Conv1d(in_channels, base, kernel_size=7, stride=1, padding=0, bias=False),
        nn.InstanceNorm1d(base, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base, base * 2, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 2, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 2, base * 4, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.ReflectionPad1d(1),
        nn.Conv1d(base * 4, base * 4, kernel_size=3, stride=2, padding=0, bias=False),
        nn.InstanceNorm1d(base * 4, affine=False, track_running_stats=False),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool1d(1),
    )
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Linear(base * 4, base * 2),
        nn.ReLU(inplace=True),
        nn.Linear(base * 2, out_features),
        _make_q_activation(output_activation),
    )
    self._init_output_head()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.features(x))

  def _init_output_head(self) -> None:
    last_linear = self.head[3]
    if not isinstance(last_linear, nn.Linear):
      return
    # Hardtanh [0, 1] can permanently kill an output if the pre-activation
    # starts below zero for all samples. Keep the initial logits near the
    # middle of the linear region so every metabolite receives gradient.
    if self.output_activation == 'hardtanh':
      nn.init.normal_(last_linear.weight, mean=0.0, std=1e-3)
      nn.init.constant_(last_linear.bias, 0.5)


class LinearPhysicsModel1D(nn.Module):
  def __init__(
      self,
      basis: np.ndarray,
      quantity_min: np.ndarray,
      quantity_max: np.ndarray,
      normalize_output: bool = True,
  ):
    super().__init__()
    self.normalize_output = normalize_output
    basis_arr = np.asarray(basis, dtype=np.float32)
    if basis_arr.ndim != 3:
      raise ValueError('basis must have shape (M, C, L)')
    q_min = np.asarray(quantity_min, dtype=np.float32).reshape(1, -1)
    q_max = np.asarray(quantity_max, dtype=np.float32).reshape(1, -1)
    q_scale = np.clip(q_max - q_min, 1e-6, None)
    self.register_buffer('basis', torch.from_numpy(basis_arr))
    self.register_buffer('q_min', torch.from_numpy(q_min))
    self.register_buffer('q_scale', torch.from_numpy(q_scale))

  @classmethod
  def from_data(
      cls,
      spectra: np.ndarray,
      quantities: np.ndarray,
      ridge: float = 1e-4,
      normalize_output: bool = True,
  ) -> 'LinearPhysicsModel1D':
    spec = _as_cl(spectra)
    q = np.asarray(quantities, dtype=np.float32)
    if spec.shape[0] != q.shape[0]:
      raise ValueError('spectra and quantities must have the same number of samples')
    s_flat = spec.reshape(spec.shape[0], -1)
    qtq = q.T @ q
    reg = ridge * np.eye(q.shape[1], dtype=np.float32)
    basis_flat = np.linalg.solve(qtq + reg, q.T @ s_flat)
    basis = basis_flat.reshape(q.shape[1], spec.shape[1], spec.shape[2])
    return cls(
        basis=basis,
        quantity_min=np.min(q, axis=0),
        quantity_max=np.max(q, axis=0),
        normalize_output=normalize_output,
    )

  def quantity_to_param(self, quantities: torch.Tensor) -> torch.Tensor:
    quantities = quantities.to(self.q_min.device)
    return (quantities - self.q_min) / self.q_scale

  def param_to_quantity(self, params: torch.Tensor) -> torch.Tensor:
    params = params.to(self.q_min.device)
    return params * self.q_scale + self.q_min

  def forward(self, params: torch.Tensor) -> torch.Tensor:
    quantities = self.param_to_quantity(params)
    out = torch.einsum('bm,mcl->bcl', quantities, self.basis)
    if self.normalize_output:
      scale = out.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
      out = out / scale
    return out


@dataclass
class REGLegacyConfig:
  in_channels: int = 2
  out_channels: int = 2
  num_metabolites: int = 5
  q_base: int = 64
  g_base: int = 64
  d_base: int = 64
  g_blocks: int = 6
  generator_mode: str = 'residual'
  residual_scale: float = 0.25
  q_activation: str = 'hardtanh'
  gan_mode: str = 'lsgan'
  lambda_adv: float = 1.0
  lambda_q_sup: float = 10.0
  lambda_q_cycle: float = 10.0
  lambda_physics: float = 5.0
  lambda_keep: float = 5.0
  lambda_delta_smooth: float = 0.0
  lr: float = 2e-4
  lr_G: Optional[float] = None
  lr_D_exp: Optional[float] = None
  beta1: float = 0.5
  beta2: float = 0.999
  pool_size: int = 0
  lr_policy: str = 'warmup_cosine'
  lr_warmup_epochs: int = 2
  lr_decay_start_epoch: int = -1
  min_lr_scale: float = 0.1
  lr_step_size: int = 10
  lr_step_gamma: float = 0.5
  physics_ridge: float = 1e-4


class REGLegacyTorch(nn.Module):
  def __init__(self, cfg: REGLegacyConfig, physics_model: LinearPhysicsModel1D):
    super().__init__()
    self.cfg = cfg
    self.physics = physics_model
    self.netQ = ConcentrationEncoder1D(
        cfg.in_channels,
        cfg.num_metabolites,
        base=cfg.q_base,
        output_activation=cfg.q_activation,
    )
    self.netG = ResnetGenerator1D(cfg.in_channels, cfg.out_channels, n_blocks=cfg.g_blocks, base=cfg.g_base)
    self.D_exp = NLayerDiscriminator1D(cfg.out_channels, base=cfg.d_base)

    self.gan_loss = GANLoss(cfg.gan_mode)
    self.l1 = nn.L1Loss()
    self.fake_exp_pool = ImagePool(cfg.pool_size)
    lr_G = cfg.lr if cfg.lr_G is None else cfg.lr_G
    lr_D_exp = cfg.lr if cfg.lr_D_exp is None else cfg.lr_D_exp

    self.opt_G = torch.optim.Adam(
        list(self.netQ.parameters()) + list(self.netG.parameters()),
        lr=lr_G,
        betas=(cfg.beta1, cfg.beta2),
    )
    self.opt_D_exp = torch.optim.Adam(self.D_exp.parameters(), lr=lr_D_exp, betas=(cfg.beta1, cfg.beta2))

    if cfg.generator_mode not in ('direct', 'residual'):
      raise ValueError("generator_mode must be 'direct' or 'residual'")

  def forward_step(self, sim_input: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    pred_params = self.netQ(sim_input)
    ideal_pred = self.physics(pred_params)
    g_out = self.netG(ideal_pred)
    if self.cfg.generator_mode == 'residual':
      fake_exp = ideal_pred + (self.cfg.residual_scale * g_out)
    else:
      fake_exp = g_out
    rec_params = self.netQ(fake_exp)
    return pred_params, ideal_pred, fake_exp, rec_params

  @staticmethod
  def _smoothness_loss(delta: torch.Tensor) -> torch.Tensor:
    if delta.shape[-1] <= 1:
      return delta.new_zeros(())
    return torch.mean(torch.abs(delta[..., 1:] - delta[..., :-1]))

  def generator_losses(
      self,
      sim_input: torch.Tensor,
      real_exp: torch.Tensor,
      sim_params: torch.Tensor,
  ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    pred_params, ideal_pred, fake_exp, rec_params = self.forward_step(sim_input)
    ideal_real = self.physics(sim_params)
    loss_adv = self.cfg.lambda_adv * self.gan_loss(self.D_exp(fake_exp), True)
    q_sup_l1 = self.l1(pred_params, sim_params)
    q_sup_mse = torch.mean((pred_params - sim_params) ** 2)
    loss_q_sup = self.cfg.lambda_q_sup * (0.5 * q_sup_l1 + 0.5 * q_sup_mse)
    q_cycle_l1 = self.l1(rec_params, sim_params)
    q_cycle_mse = torch.mean((rec_params - sim_params) ** 2)
    loss_q_cycle = self.cfg.lambda_q_cycle * (0.5 * q_cycle_l1 + 0.5 * q_cycle_mse)
    loss_physics = self.cfg.lambda_physics * self.l1(ideal_pred, ideal_real)
    loss_keep = self.cfg.lambda_keep * self.l1(fake_exp, ideal_pred)
    delta = fake_exp - ideal_pred
    loss_smooth = self.cfg.lambda_delta_smooth * self._smoothness_loss(delta)
    total = loss_adv + loss_q_sup + loss_q_cycle + loss_physics + loss_keep + loss_smooth
    return total, {
        'adv_exp': loss_adv,
        'q_sup': loss_q_sup,
        'q_cycle': loss_q_cycle,
        'physics_sim': loss_physics,
        'keep_exp': loss_keep,
        'smooth_exp': loss_smooth,
        'fake_exp': fake_exp,
    }

  def train_step(
      self,
      sim_input: torch.Tensor,
      real_exp: torch.Tensor,
      sim_params: torch.Tensor,
      device: torch.device,
  ) -> Dict[str, float]:
    self.train()
    sim_input = sim_input.to(device)
    real_exp = real_exp.to(device)
    sim_params = sim_params.to(device)

    self.opt_G.zero_grad(set_to_none=True)
    loss_G_total, losses = self.generator_losses(sim_input, real_exp, sim_params)
    loss_G_total.backward()
    self.opt_G.step()

    if self.cfg.lambda_adv > 0.0:
      self.opt_D_exp.zero_grad(set_to_none=True)
      fake_exp_det = self.fake_exp_pool.query(losses['fake_exp'])
      pred_real = self.D_exp(real_exp)
      pred_fake = self.D_exp(fake_exp_det)
      loss_D_exp = 0.5 * (self.gan_loss(pred_real, True) + self.gan_loss(pred_fake, False))
      loss_D_exp.backward()
      self.opt_D_exp.step()
    else:
      loss_D_exp = sim_input.new_zeros(())

    return {
        'G_total': float(loss_G_total.item()),
        'adv_exp': float(losses['adv_exp'].item()),
        'q_sup': float(losses['q_sup'].item()),
        'q_cycle': float(losses['q_cycle'].item()),
        'physics_sim': float(losses['physics_sim'].item()),
        'keep_exp': float(losses['keep_exp'].item()),
        'smooth_exp': float(losses['smooth_exp'].item()),
        'D_exp': float(loss_D_exp.item()),
    }


def _param_count(module: nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


def save_architecture_report(model: REGLegacyTorch, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  basis_shape = tuple(model.physics.basis.shape)
  sections = [
      f"{prefix} REG Legacy Architecture",
      "",
      f"generator_mode: {model.cfg.generator_mode}",
      f"residual_scale: {model.cfg.residual_scale}",
      f"q_activation: {model.cfg.q_activation}",
      "",
      f"netQ parameters: {_param_count(model.netQ):,}",
      str(model.netQ),
      "",
      f"netG parameters: {_param_count(model.netG):,}",
      str(model.netG),
      "",
      f"D_exp parameters: {_param_count(model.D_exp):,}",
      str(model.D_exp),
      "",
      f"physics basis shape: {basis_shape}",
  ]
  with open(os.path.join(out_dir, f'{prefix}_architecture.txt'), 'w') as f:
    f.write("\n".join(sections))


def save_config_report(cfg: REGLegacyConfig, out_dir: str, prefix: str) -> None:
  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, f'{prefix}_model_config.json'), 'w') as f:
    json.dump(asdict(cfg), f, indent=2)


def save_best_report(
    out_dir: str,
    prefix: str,
    epoch: int,
    metrics: Dict[str, float],
    filename: Optional[str] = None,
    selection_metric: Optional[str] = None,
) -> None:
  os.makedirs(out_dir, exist_ok=True)
  payload = {'best_epoch': epoch, 'metrics': metrics}
  if selection_metric is not None:
    payload['selection_metric'] = selection_metric
    payload['selection_value'] = metrics.get(selection_metric)
  report_name = f'{prefix}_best_metrics.json' if filename is None else filename
  with open(os.path.join(out_dir, report_name), 'w') as f:
    json.dump(payload, f, indent=2)


def save_training_checkpoint(
    model: REGLegacyTorch,
    out_dir: str,
    filename: str,
    epoch: int,
    total_epochs: int,
    history: Dict[str, list],
    cfg: REGLegacyConfig,
    numpy_rng_state=None,
    sched_G=None,
    sched_D_exp=None,
) -> None:
  os.makedirs(out_dir, exist_ok=True)
  checkpoint = {
      'epoch': epoch,
      'total_epochs': total_epochs,
      'cfg': asdict(cfg),
      'history': history,
      'rng_state': {
          'torch_cpu': torch.get_rng_state(),
          'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
      },
      'numpy_rng_state': numpy_rng_state,
      'model_state': {
          'netQ': model.netQ.state_dict(),
          'netG': model.netG.state_dict(),
          'D_exp': model.D_exp.state_dict(),
          'physics_basis': model.physics.basis.detach().cpu(),
          'physics_q_min': model.physics.q_min.detach().cpu(),
          'physics_q_scale': model.physics.q_scale.detach().cpu(),
      },
      'optimizer_state': {
          'G': model.opt_G.state_dict(),
          'D_exp': model.opt_D_exp.state_dict(),
      },
      'scheduler_state': {
          'G': None if sched_G is None else sched_G.state_dict(),
          'D_exp': None if sched_D_exp is None else sched_D_exp.state_dict(),
      },
  }
  torch.save(checkpoint, os.path.join(out_dir, filename))


def load_training_checkpoint(
    path: str,
    model: REGLegacyTorch,
    device: torch.device,
    sched_G=None,
    sched_D_exp=None,
    *,
    restore_optimizers: bool = True,
    restore_rng: bool = True,
) -> Dict[str, object]:
  checkpoint = torch.load(path, map_location=device)
  model_state = checkpoint['model_state']
  model.netQ.load_state_dict(model_state['netQ'])
  model.netG.load_state_dict(model_state['netG'])
  model.D_exp.load_state_dict(model_state['D_exp'])
  model.physics.basis.copy_(model_state['physics_basis'].to(device))
  model.physics.q_min.copy_(model_state['physics_q_min'].to(device))
  model.physics.q_scale.copy_(model_state['physics_q_scale'].to(device))

  optimizer_state = checkpoint.get('optimizer_state', {})
  if restore_optimizers and optimizer_state:
    model.opt_G.load_state_dict(optimizer_state['G'])
    model.opt_D_exp.load_state_dict(optimizer_state['D_exp'])

  scheduler_state = checkpoint.get('scheduler_state', {})
  if restore_optimizers and sched_G is not None and scheduler_state.get('G') is not None:
    sched_G.load_state_dict(scheduler_state['G'])
  if restore_optimizers and sched_D_exp is not None and scheduler_state.get('D_exp') is not None:
    sched_D_exp.load_state_dict(scheduler_state['D_exp'])

  if restore_rng:
    rng_state = checkpoint.get('rng_state', {})
    torch_cpu = rng_state.get('torch_cpu')
    if torch_cpu is not None:
      if not isinstance(torch_cpu, torch.Tensor):
        torch_cpu = torch.as_tensor(torch_cpu, dtype=torch.uint8)
      else:
        torch_cpu = torch_cpu.detach().to(dtype=torch.uint8, device='cpu')
      torch.set_rng_state(torch_cpu)
    torch_cuda = rng_state.get('torch_cuda')
    if torch.cuda.is_available() and torch_cuda is not None:
      cuda_states = []
      for state in torch_cuda:
        if not isinstance(state, torch.Tensor):
          state = torch.as_tensor(state, dtype=torch.uint8)
        else:
          state = state.detach().to(dtype=torch.uint8, device='cpu')
        cuda_states.append(state)
      torch.cuda.set_rng_state_all(cuda_states)
  return checkpoint


def load_reg_legacy_model_for_inference(
    base_dir: str,
    prefix: str,
    device: torch.device,
    checkpoint_kind: str = 'root',
) -> REGLegacyTorch:
  base = Path(base_dir)
  config_path = base / 'checkpoints' / f'{prefix}_model_config.json'
  latest_path = base / 'checkpoints' / f'{prefix}_latest.pt'
  best_path = base / 'checkpoints' / f'{prefix}_best.pt'
  q_path = base / f'{prefix}_Q.pth'
  g_path = base / f'{prefix}_G.pth'
  d_path = base / f'{prefix}_D.pth'
  physics_path = base / f'{prefix}_physics.pth'

  cfg_data = None
  if config_path.exists():
    with open(config_path) as f:
      cfg_data = json.load(f)
  elif latest_path.exists():
    cfg_data = torch.load(latest_path, map_location='cpu').get('cfg')
  elif best_path.exists():
    cfg_data = torch.load(best_path, map_location='cpu').get('cfg')
  else:
    raise FileNotFoundError(f'No REG legacy config found under {base}')

  cfg_data = dict(cfg_data)
  cfg_data.setdefault('generator_mode', 'direct')
  cfg_data.setdefault('residual_scale', 1.0)
  cfg_data.setdefault('q_activation', _detect_q_activation_from_architecture(base, prefix))
  cfg = REGLegacyConfig(**cfg_data)

  if physics_path.exists():
    physics_state = torch.load(physics_path, map_location='cpu')
    basis = physics_state['basis'].numpy().astype(np.float32)
    q_min = physics_state['q_min'].numpy().reshape(-1).astype(np.float32)
    q_scale = physics_state['q_scale'].numpy().reshape(-1).astype(np.float32)
    physics = LinearPhysicsModel1D(
        basis=basis,
        quantity_min=q_min,
        quantity_max=(q_min + q_scale).astype(np.float32),
        normalize_output=True,
    ).to(device)
  else:
    raise FileNotFoundError(f'Missing physics weights: {physics_path}')

  model = REGLegacyTorch(cfg, physics).to(device)

  if checkpoint_kind == 'root' and q_path.exists() and g_path.exists():
    model.netQ.load_state_dict(torch.load(q_path, map_location=device))
    model.netG.load_state_dict(torch.load(g_path, map_location=device))
    if d_path.exists():
      model.D_exp.load_state_dict(torch.load(d_path, map_location=device))
  else:
    ckpt_path = best_path if checkpoint_kind == 'best' else latest_path
    if checkpoint_kind == 'root':
      ckpt_path = latest_path if latest_path.exists() else best_path
    if ckpt_path is None or not ckpt_path.exists():
      raise FileNotFoundError(f'Checkpoint kind {checkpoint_kind!r} not found under {base}')
    load_training_checkpoint(
        str(ckpt_path),
        model,
        device,
        restore_optimizers=False,
        restore_rng=False,
    )

  model.eval()
  return model


def _history_template(metabolite_names: Optional[list[str]] = None) -> Dict[str, list]:
  keys = list(HISTORY_KEYS) + _per_met_history_keys(metabolite_names)
  return {k: [] for k in keys}


def _merge_history(saved_history: Optional[Dict[str, list]], metabolite_names: Optional[list[str]] = None) -> Dict[str, list]:
  history = _history_template(metabolite_names)
  if not saved_history:
    return history
  for key, value in saved_history.items():
    history[key] = list(value)
  return history


def _append_history_metric(history: Dict[str, list], key: str, value) -> None:
  if key not in history:
    history[key] = []
  history[key].append(value)


def _warn_resume_cfg_diff(current_cfg: REGLegacyConfig, saved_cfg: Optional[dict], checkpoint_path: str) -> None:
  if not saved_cfg:
    return
  current = asdict(current_cfg)
  diffs = [k for k, v in current.items() if saved_cfg.get(k) != v]
  if diffs:
    details = ", ".join(f"{k}: saved={saved_cfg.get(k)!r} current={current[k]!r}" for k in diffs)
    print(f"Warning: resume config differs from checkpoint {checkpoint_path}: {details}")


def evaluate_reg_legacy_torch(
    model: REGLegacyTorch,
    sim_data: np.ndarray,
    sim_quantities: np.ndarray,
    exp_data: np.ndarray,
    batch_size: int,
    device: torch.device,
    metabolite_names: Optional[list[str]] = None,
) -> Dict[str, object]:
  sim_cl = _as_cl(sim_data)
  sim_q = np.asarray(sim_quantities, dtype=np.float32)
  exp_cl = _as_cl(exp_data)
  n_eval = min(sim_cl.shape[0], sim_q.shape[0], exp_cl.shape[0])
  if n_eval <= 0:
    raise ValueError('Validation arrays must contain at least one sample.')

  total = 0.0
  adv_sum = 0.0
  q_sup_sum = 0.0
  q_cycle_sum = 0.0
  physics_sum = 0.0
  keep_sum = 0.0
  smooth_sum = 0.0
  pred_mae_sum = 0.0
  recon_mae_sum = 0.0
  num_batches = 0
  num_samples = 0
  pred_abs_sum = None
  recon_abs_sum = None
  pred_bias_sum = None
  recon_bias_sum = None

  model.eval()
  with torch.no_grad():
    for start in range(0, n_eval, batch_size):
      end = min(start + batch_size, n_eval)
      sim_batch = torch.from_numpy(sim_cl[start:end]).to(device)
      exp_batch = torch.from_numpy(exp_cl[start:end]).to(device)
      sim_q_batch = torch.from_numpy(sim_q[start:end]).to(device)
      sim_params = model.physics.quantity_to_param(sim_q_batch)
      total_loss, losses = model.generator_losses(sim_batch, exp_batch, sim_params)
      pred_params, _, _, rec_params = model.forward_step(sim_batch)
      pred_q = model.physics.param_to_quantity(pred_params)
      rec_q = model.physics.param_to_quantity(rec_params)
      total += float(total_loss.item())
      adv_sum += float(losses['adv_exp'].item())
      q_sup_sum += float(losses['q_sup'].item())
      q_cycle_sum += float(losses['q_cycle'].item())
      physics_sum += float(losses['physics_sim'].item())
      keep_sum += float(losses['keep_exp'].item())
      smooth_sum += float(losses['smooth_exp'].item())
      batch_count = end - start
      pred_mae_sum += float(torch.abs(pred_q - sim_q_batch).mean().item()) * batch_count
      recon_mae_sum += float(torch.abs(rec_q - sim_q_batch).mean().item()) * batch_count
      pred_diff = (pred_q - sim_q_batch).detach().cpu().numpy().astype(np.float64)
      rec_diff = (rec_q - sim_q_batch).detach().cpu().numpy().astype(np.float64)
      if pred_abs_sum is None:
        pred_abs_sum = np.sum(np.abs(pred_diff), axis=0)
        recon_abs_sum = np.sum(np.abs(rec_diff), axis=0)
        pred_bias_sum = np.sum(pred_diff, axis=0)
        recon_bias_sum = np.sum(rec_diff, axis=0)
      else:
        pred_abs_sum += np.sum(np.abs(pred_diff), axis=0)
        recon_abs_sum += np.sum(np.abs(rec_diff), axis=0)
        pred_bias_sum += np.sum(pred_diff, axis=0)
        recon_bias_sum += np.sum(rec_diff, axis=0)
      num_batches += 1
      num_samples += batch_count

  denom = max(1, num_batches)
  sample_denom = max(1, num_samples)
  metrics: Dict[str, object] = {
      'val_total': total / denom,
      'val_adv_exp': adv_sum / denom,
      'val_q_sup': q_sup_sum / denom,
      'val_q_cycle': q_cycle_sum / denom,
      'val_physics_sim': physics_sum / denom,
      'val_keep_exp': keep_sum / denom,
      'val_smooth_exp': smooth_sum / denom,
      'val_pred_concentration_mae': pred_mae_sum / sample_denom,
      'val_recon_concentration_mae': recon_mae_sum / sample_denom,
  }
  if pred_abs_sum is not None and metabolite_names:
    per_met: Dict[str, Dict[str, float]] = {}
    for idx, met in enumerate(metabolite_names):
      per_met[met] = {
          'val_pred_mae': float(pred_abs_sum[idx] / sample_denom),
          'val_recon_mae': float(recon_abs_sum[idx] / sample_denom),
          'val_pred_bias': float(pred_bias_sum[idx] / sample_denom),
          'val_recon_bias': float(recon_bias_sum[idx] / sample_denom),
      }
    metrics['per_metabolite'] = per_met
  return metrics


def train_reg_legacy_torch(
    sim_data: np.ndarray,
    sim_quantities: np.ndarray,
    exp_data: np.ndarray,
    physics_fit_spectra: np.ndarray,
    physics_fit_quantities: np.ndarray,
    epochs: int = 100,
    batch_size: int = 8,
    cfg: Optional[REGLegacyConfig] = None,
    out_dir: Optional[str] = None,
    checkpoint_prefix: str = 'REG',
    save_every: int = 10,
    resume_from: Optional[str] = None,
    val_sim: Optional[np.ndarray] = None,
    val_sim_q: Optional[np.ndarray] = None,
    val_exp: Optional[np.ndarray] = None,
    val_every: int = 1,
    val_batch_size: Optional[int] = None,
    verbose: int = 1,
    metabolite_names: Optional[list[str]] = None,
) -> Tuple[REGLegacyTorch, Dict[str, list]]:
  if cfg is None:
    cfg = REGLegacyConfig()
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  sim_cl = _as_cl(sim_data)
  sim_q = np.asarray(sim_quantities, dtype=np.float32)
  exp_cl = _as_cl(exp_data)
  if sim_cl.shape[0] != sim_q.shape[0]:
    raise ValueError('sim_data and sim_quantities must contain the same number of samples')
  if sim_cl.shape[0] <= 0 or exp_cl.shape[0] <= 0:
    raise ValueError('Training arrays must not be empty')

  physics_model = LinearPhysicsModel1D.from_data(
      physics_fit_spectra,
      physics_fit_quantities,
      ridge=cfg.physics_ridge,
      normalize_output=True,
  ).to(device)
  cfg.num_metabolites = int(sim_q.shape[1])
  model = REGLegacyTorch(cfg, physics_model).to(device)

  if out_dir:
    save_architecture_report(model, out_dir, checkpoint_prefix)
    save_config_report(cfg, out_dir, checkpoint_prefix)

  sched_G = build_scheduler(
      model.opt_G,
      policy=cfg.lr_policy,
      total_epochs=epochs,
      warmup_epochs=cfg.lr_warmup_epochs,
      decay_start_epoch=cfg.lr_decay_start_epoch,
      min_lr_scale=cfg.min_lr_scale,
      step_size=cfg.lr_step_size,
      step_gamma=cfg.lr_step_gamma,
  )
  sched_D_exp = None
  if cfg.lambda_adv > 0.0:
    sched_D_exp = build_scheduler(
        model.opt_D_exp,
        policy=cfg.lr_policy,
        total_epochs=epochs,
        warmup_epochs=cfg.lr_warmup_epochs,
        decay_start_epoch=cfg.lr_decay_start_epoch,
        min_lr_scale=cfg.min_lr_scale,
        step_size=cfg.lr_step_size,
        step_gamma=cfg.lr_step_gamma,
    )

  val_sim_cl = None if val_sim is None else _as_cl(val_sim)
  val_sim_q_cl = None if val_sim_q is None else np.asarray(val_sim_q, dtype=np.float32)
  val_exp_cl = None if val_exp is None else _as_cl(val_exp)
  has_val = (
      val_sim_cl is not None and val_sim_q_cl is not None and val_exp_cl is not None
      and len(val_sim_cl) > 0 and len(val_sim_q_cl) > 0 and len(val_exp_cl) > 0
  )
  val_batch_size = batch_size if not val_batch_size or val_batch_size <= 0 else val_batch_size

  history = _history_template(metabolite_names)
  start_epoch = 1
  best_val_total = None
  best_val_recon_concentration_mae = None
  rng = np.random.default_rng(42)
  if resume_from:
    checkpoint = load_training_checkpoint(
        resume_from,
        model,
        device,
        sched_G=sched_G,
        sched_D_exp=sched_D_exp,
    )
    _warn_resume_cfg_diff(cfg, checkpoint.get('cfg'), resume_from)
    history = _merge_history(checkpoint.get('history'), metabolite_names)
    saved_rng_state = checkpoint.get('numpy_rng_state')
    if saved_rng_state is not None:
      rng.bit_generator.state = saved_rng_state
    start_epoch = int(checkpoint.get('epoch', 0)) + 1
    for value in history['best_val_total']:
      if value is not None:
        best_val_total = value if best_val_total is None else min(best_val_total, value)
    for value in history['best_val_recon_concentration_mae']:
      if value is not None:
        best_val_recon_concentration_mae = (
            value if best_val_recon_concentration_mae is None else min(best_val_recon_concentration_mae, value)
        )
    if verbose:
      print(f"Resuming {checkpoint_prefix} from {resume_from} at epoch {start_epoch}")

  num_sim, num_exp = sim_cl.shape[0], exp_cl.shape[0]
  steps_per_epoch = max(1, max(num_sim, num_exp) // batch_size)
  sim_params_all = model.physics.quantity_to_param(torch.from_numpy(sim_q)).cpu().numpy().astype(np.float32)

  for ep in range(start_epoch, epochs + 1):
    idx_sim = rng.permutation(num_sim)
    idx_exp = rng.permutation(num_exp)
    pos_sim = 0
    pos_exp = 0
    last_losses = None
    for _ in range(steps_per_epoch):
      sim_batch = sim_cl[idx_sim[pos_sim:pos_sim + batch_size]]
      sim_params_batch = sim_params_all[idx_sim[pos_sim:pos_sim + batch_size]]
      exp_batch = exp_cl[idx_exp[pos_exp:pos_exp + batch_size]]
      if sim_batch.shape[0] < batch_size:
        pos_sim = 0
        idx_sim = rng.permutation(num_sim)
        sim_batch = sim_cl[idx_sim[pos_sim:pos_sim + batch_size]]
        sim_params_batch = sim_params_all[idx_sim[pos_sim:pos_sim + batch_size]]
      if exp_batch.shape[0] < batch_size:
        pos_exp = 0
        idx_exp = rng.permutation(num_exp)
        exp_batch = exp_cl[idx_exp[pos_exp:pos_exp + batch_size]]
      pos_sim += batch_size
      pos_exp += batch_size
      sim_input = torch.from_numpy(sim_batch)
      real_exp = torch.from_numpy(exp_batch)
      sim_params = torch.from_numpy(sim_params_batch)
      last_losses = model.train_step(sim_input, real_exp, sim_params, device)

    if last_losses is not None:
      for k, v in last_losses.items():
        history[k].append(v)
      history['lr_G'].append(float(model.opt_G.param_groups[0]['lr']))
      history['lr_D_exp'].append(float(model.opt_D_exp.param_groups[0]['lr']))

    val_metrics = None
    is_new_best_total = False
    is_new_best_recon = False
    if has_val and ep % max(1, val_every) == 0:
      val_metrics = evaluate_reg_legacy_torch(
          model,
          val_sim_cl,
          val_sim_q_cl,
          val_exp_cl,
          val_batch_size,
          device,
          metabolite_names=metabolite_names,
      )
      current_val_total = val_metrics['val_total']
      current_val_recon = val_metrics['val_recon_concentration_mae']
      if best_val_total is None or current_val_total < best_val_total:
        best_val_total = current_val_total
        is_new_best_total = True
      if best_val_recon_concentration_mae is None or current_val_recon < best_val_recon_concentration_mae:
        best_val_recon_concentration_mae = current_val_recon
        is_new_best_recon = True
    _append_history_metric(history, 'val_total', None if val_metrics is None else float(val_metrics['val_total']))
    _append_history_metric(history, 'val_adv_exp', None if val_metrics is None else float(val_metrics['val_adv_exp']))
    _append_history_metric(history, 'val_q_sup', None if val_metrics is None else float(val_metrics['val_q_sup']))
    _append_history_metric(history, 'val_q_cycle', None if val_metrics is None else float(val_metrics['val_q_cycle']))
    _append_history_metric(history, 'val_physics_sim', None if val_metrics is None else float(val_metrics['val_physics_sim']))
    _append_history_metric(history, 'val_keep_exp', None if val_metrics is None else float(val_metrics['val_keep_exp']))
    _append_history_metric(history, 'val_smooth_exp', None if val_metrics is None else float(val_metrics['val_smooth_exp']))
    _append_history_metric(
        history,
        'val_pred_concentration_mae',
        None if val_metrics is None else float(val_metrics['val_pred_concentration_mae']),
    )
    _append_history_metric(
        history,
        'val_recon_concentration_mae',
        None if val_metrics is None else float(val_metrics['val_recon_concentration_mae']),
    )
    _append_history_metric(history, 'best_val_total', None if best_val_total is None else float(best_val_total))
    _append_history_metric(
        history,
        'best_val_recon_concentration_mae',
        None if best_val_recon_concentration_mae is None else float(best_val_recon_concentration_mae),
    )
    for met in metabolite_names or []:
      per_met = None if val_metrics is None else val_metrics.get('per_metabolite', {}).get(met)
      _append_history_metric(
          history,
          f'val_pred_mae_{met}',
          None if per_met is None else float(per_met['val_pred_mae']),
      )
      _append_history_metric(
          history,
          f'val_recon_mae_{met}',
          None if per_met is None else float(per_met['val_recon_mae']),
      )
      _append_history_metric(
          history,
          f'val_pred_bias_{met}',
          None if per_met is None else float(per_met['val_pred_bias']),
      )
      _append_history_metric(
          history,
          f'val_recon_bias_{met}',
          None if per_met is None else float(per_met['val_recon_bias']),
      )

    if is_new_best_total and out_dir and val_metrics is not None:
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_best_val_total.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )
      save_best_report(
          out_dir,
          checkpoint_prefix,
          ep,
          val_metrics,
          filename=f'{checkpoint_prefix}_best_val_total_metrics.json',
          selection_metric='val_total',
      )

    if is_new_best_recon and out_dir and val_metrics is not None:
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_best.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )
      save_best_report(
          out_dir,
          checkpoint_prefix,
          ep,
          val_metrics,
          filename=f'{checkpoint_prefix}_best_metrics.json',
          selection_metric='val_recon_concentration_mae',
      )

    if out_dir and (ep % max(1, save_every) == 0 or ep == epochs):
      save_training_checkpoint(
          model,
          out_dir,
          filename=f'{checkpoint_prefix}_latest.pt',
          epoch=ep,
          total_epochs=epochs,
          history=history,
          cfg=cfg,
          numpy_rng_state=rng.bit_generator.state,
          sched_G=sched_G,
          sched_D_exp=sched_D_exp,
      )

    if verbose:
      msg = (
          f"Epoch {ep}/{epochs} - "
          f"G_total={history['G_total'][-1]:.4f} "
          f"adv_exp={history['adv_exp'][-1]:.4f} "
          f"q_sup={history['q_sup'][-1]:.4f} "
          f"q_cycle={history['q_cycle'][-1]:.4f} "
          f"keep_exp={history['keep_exp'][-1]:.4f} "
          f"smooth_exp={history['smooth_exp'][-1]:.4f} "
          f"D_exp={history['D_exp'][-1]:.4f}"
      )
      if val_metrics is not None:
        msg += (
            f" val={val_metrics['val_total']:.4f}"
            f" best_total={best_val_total:.4f}"
            f" val_recon_mae={val_metrics['val_recon_concentration_mae']:.4f}"
            f" best_recon_mae={best_val_recon_concentration_mae:.4f}"
        )
      print(msg)

    if sched_G is not None:
      if isinstance(sched_G, ReduceLROnPlateau):
        sched_G.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['G_total'][-1])
      else:
        sched_G.step()
    if sched_D_exp is not None:
      if isinstance(sched_D_exp, ReduceLROnPlateau):
        sched_D_exp.step(history['val_total'][-1] if history['val_total'][-1] is not None else history['D_exp'][-1])
      else:
        sched_D_exp.step()

  return model, history
