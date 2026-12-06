#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (C) 2026 Frank C Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Schedule the clean MIDL rerun: every ready step, one GPU step per GPU, resumable.

The steps are defined in clean_rerun_steps.py, which is reloaded on every
round, so steps can be added while the rerun runs. ROOT/outputs must be a fresh
rerun root (it holds the marker file .donor_rerun_root); nothing released is read
or written. Steps that are running are recorded with their process id in
outputs/pipeline_logs/running.json, so a restarted scheduler waits for them
instead of starting them twice.

  plan                                      state of every step
  run --gpus 2 3 [--add-gpu-when 0=FILE]    run; FILE is a JSON status file whose
                                            "status" COMPLETE releases that GPU

A GPU id may carry a slot suffix (--gpus 0#1 0#2 0#3): each slot runs one step and
the step sees the device before '#', so several small fits share one large GPU.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from models.cyclegan.GAN_check.analysis import clean_rerun_steps as defs

STEPS = "models.cyclegan.GAN_check.analysis.clean_rerun_steps"

ROOT = defs.ROOT
LOGS = ROOT / "outputs/pipeline_logs"
RETRIES = 3  # attempts per step


def finished() -> set:
  """Stages without a receipt of their own that exited cleanly (freeze, export)."""
  record = LOGS / "finished.json"
  return set(json.loads(record.read_text())) if record.is_file() else set()


def alive(pid: int) -> bool:
  """Whether a process id is running."""
  if pid <= 0:
    return False
  try:
    os.kill(pid, 0)
  except OSError:
    return False
  return True


def external() -> dict:
  """Return steps an earlier scheduler started that still run: name -> {pid, gpu}."""
  record = LOGS / "running.json"
  if not record.is_file():
    return {}
  return {name: info for name, info in json.loads(record.read_text()).items() if alive(info["pid"])}


def state(step, running=()) -> str:
  """DONE, RUNNING, PENDING, MISSING (no command) or BLOCKED (missing required input)."""
  if step.name in running:
    return "RUNNING"
  if step.done and all(defs.accepted(p, st) for p, st in step.done):
    return "DONE"
  if step.extra.get("sentinel") and step.name in finished():
    return "DONE"
  if step.command is None:
    return "MISSING"
  absent = [r for r in step.requires if not (ROOT / r).exists()]
  return f"BLOCKED (missing {', '.join(absent)})" if absent else "PENDING"


def ordered(all_steps):
  """Return the steps in dependency order."""
  names = {st.name: st for st in all_steps}
  seen, order = set(), []

  def visit(st):
    if st.name in seen:
      return
    seen.add(st.name)
    for need in st.needs:
      visit(names[need])
    order.append(st)

  for st in all_steps:
    visit(st)
  return order


def check_root() -> None:
  """Refuse to run outside a fresh rerun root."""
  outputs = ROOT / "outputs"
  if not (outputs.resolve() / defs.MARKER).is_file() or "results-mrs-gen" in str(outputs.resolve()):
    raise SystemExit(f"{outputs} is not a fresh rerun root")


def plan() -> None:
  """Print the state of every step."""
  running = external()
  for st in ordered(defs.steps()):
    print(f"{state(st, running):<12} {'GPU' if st.gpu else 'CPU'} {st.name}  <- {', '.join(st.needs) or '-'}"
          + (f"  [{st.note}]" if st.note else ""))


def run(gpus: list[str], later: dict[str, Path]) -> int:
  """Run every ready step until nothing is runnable or running."""
  global defs
  check_root()
  LOGS.mkdir(exist_ok=True)
  running, failed, tries, retry_at = {}, set(), {}, {}
  pool = list(gpus)
  while True:
    defs = importlib.reload(importlib.import_module(STEPS))
    all_steps = ordered(defs.steps())
    names = {st.name: st for st in all_steps}
    for gpu_id, status in list(later.items()):
      try:
        if json.loads(status.read_text()).get("status") == "COMPLETE":
          pool.append(gpu_id)
          del later[gpu_id]
          print(f"GPU {gpu_id} released by {status}", flush=True)
      except (OSError, ValueError):
        pass
    for name, (process, _gpu, log) in list(running.items()):
      if process.poll() is None:
        continue
      log.close()
      del running[name]
      if names.get(name) and names[name].extra.get("sentinel") and not process.returncode:
        (LOGS / "finished.json").write_text(json.dumps(sorted(finished() | {name})) + "\n")
      if process.returncode or (name in names and state(names[name]) != "DONE"):
        tries[name] = tries.get(name, 0) + 1
        if tries[name] < RETRIES:
          # First writers of shared records (environment, initial weights) race; a retry reads the winner's file.
          retry_at[name] = time.time() + 20
          print(f"RETRY {name} (exit {process.returncode}, attempt {tries[name]})", flush=True)
        else:
          failed.add(name)
          print(f"FAILED {name} (exit {process.returncode})", flush=True)
      else:
        print(f"done {name}", flush=True)
    others = external()
    busy = {gpu for _, gpu, _ in running.values()} | {info["gpu"] for info in others.values()}
    free = [g for g in pool if g not in busy]
    launched = False
    for st in all_steps:
      if st.name in running or st.name in others or st.name in failed or state(st) != "PENDING":
        continue
      if retry_at.get(st.name, 0) > time.time():
        continue
      if any(state(names[n], others) != "DONE" for n in st.needs):
        continue
      if st.gpu and not free:
        continue
      if not st.gpu and any(not names[n].gpu for n in running if n in names):
        continue  # one CPU step at a time; bank construction is memory heavy
      gpu = free.pop(0) if st.gpu else None
      command = st.command() if callable(st.command) else st.command
      env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
             "CUDA_VISIBLE_DEVICES": gpu.split("#")[0] if gpu is not None else "-1"}
      log = (LOGS / f"{st.name.replace('/', '_').replace(':', '__')}-{time.time_ns()}.log").open("x")
      process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
      running[st.name] = (process, gpu, log)
      print(f"start {st.name} on {'GPU ' + gpu if gpu is not None else 'CPU'}", flush=True)
      launched = True
    (LOGS / "running.json").write_text(json.dumps(
        {name: {"pid": p.pid, "gpu": g} for name, (p, g, _) in running.items()} | {
            name: info for name, info in others.items() if name not in running}, indent=1) + "\n")
    if not running and not launched and not others and not later and not any(
        t > time.time() for n, t in retry_at.items() if n not in failed):
      break
    time.sleep(10)
  blocked = [st.name for st in ordered(defs.steps()) if state(st) != "DONE"]
  print(f"finished: {len(blocked)} not done, {len(failed)} failed: {sorted(failed)}", flush=True)
  return 1 if blocked else 0


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("stage", choices=("plan", "run"))
  parser.add_argument("--steps", default=STEPS, help="module defining steps() (default: the full replay)")
  parser.add_argument("--gpus", nargs="+", default=["0"])
  parser.add_argument("--add-gpu-when", nargs="*", default=[],
                      help="GPU=STATUS_JSON: add the GPU once that file reports status COMPLETE")
  args = parser.parse_args()
  STEPS = args.steps
  defs = importlib.import_module(STEPS)
  if args.stage == "plan":
    plan()
  else:
    sys.exit(run(args.gpus, {k: Path(v) for k, v in (item.split("=", 1) for item in args.add_gpu_when)}))
