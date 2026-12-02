"""diffusers' FlowMatchEulerDiscreteScheduler sigmas and timesteps as float32 bit patterns, for FlowMatchSigmaParityTests.

Each case is run the way its diffusers pipeline runs the scheduler: `sigmas = np.linspace(1.0, 1 / N, N)` passed to
`set_timesteps` together with the pipeline's own mu (`calculate_shift` or `compute_empirical_mu`). On that path
diffusers casts the grid to float32 first and shifts in float32, so the result depends on the order of the float32
operations, and the test asserts bit equality. Needs torch, numpy and diffusers with the Flux, Flux2, Qwen-Image and
Krea 2 pipelines (`pip install 'diffusers>=0.43' transformers`):

    python tests/python-reference/dump_flow_match_sigmas.py --out tests/HartsyInference.Diffusion.Tests/Fixtures/flow_match_sigmas_diffusers.json

The terminal stretch divides a float32 scalar by a Python float, which numpy 2 keeps in float32 and numpy 1 promoted to
float64, so the file records the numpy version. One-step cases with a shift terminal are left out: diffusers divides
zero by zero there.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift as krea2_calculate_shift

COMMON = {"num_train_timesteps": 1000, "invert_sigmas": False, "stochastic_sampling": False,
          "time_shift_type": "exponential", "use_beta_sigmas": False, "use_exponential_sigmas": False,
          "use_karras_sigmas": False}
# scheduler/scheduler_config.json of black-forest-labs/FLUX.1-dev, FLUX.2-klein-base-4B and Qwen/Qwen-Image.
FAMILIES = {
    "flux_dev": {**COMMON, "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 4096, "max_shift": 1.15,
                 "shift": 3.0, "shift_terminal": None, "use_dynamic_shifting": True},
    "flux2_klein": {**COMMON, "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 4096, "max_shift": 1.15,
                    "shift": 3.0, "shift_terminal": None, "use_dynamic_shifting": True},
    "qwen_image": {**COMMON, "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 8192, "max_shift": 0.9,
                   "shift": 1.0, "shift_terminal": 0.02, "use_dynamic_shifting": True},
    # diffusers names no hub repo for Krea 2, so no scheduler config was read: these are the fallbacks pipeline_krea2.py
    # reads, and dynamic shifting with no shift terminal is assumed.
    "krea2": {**COMMON, "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 6400, "max_shift": 1.15,
              "shift": 1.0, "shift_terminal": None, "use_dynamic_shifting": True},
    "krea2_distilled": {**COMMON, "base_image_seq_len": 256, "base_shift": 0.5, "max_image_seq_len": 6400, "max_shift": 1.15,
                        "shift": 1.0, "shift_terminal": None, "use_dynamic_shifting": True},
}
TOKENS = {"flux_dev": [256, 1024, 2304, 4096, 9216], "flux2_klein": [6, 256, 1024, 2025, 4096, 4300, 16384],
          "qwen_image": [256, 1024, 4096, 8192, 16384], "krea2": [256, 1024, 4096, 6400, 9216], "krea2_distilled": [4096]}
STEPS = {"flux_dev": [1, 2, 4, 8, 20, 28, 50], "flux2_klein": [1, 3, 4, 20, 28, 50], "qwen_image": [2, 4, 8, 20, 40, 50],
         "krea2": [1, 4, 8, 20, 28, 50], "krea2_distilled": [1, 2, 3, 4, 6, 8, 12, 28]}


def bits(values) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in values]


def mu_for(family: str, tokens: int, steps: int) -> float:
    config = FAMILIES[family]
    if family == "flux2_klein":
        return float(compute_empirical_mu(image_seq_len=tokens, num_steps=steps))
    if family == "krea2_distilled":
        return 1.15  # pipeline_krea2.py: `if self.config.is_distilled: mu = 1.15`, whatever the token count
    if family == "krea2":
        return float(krea2_calculate_shift(tokens, config["base_image_seq_len"], config["max_image_seq_len"],
                                           config["base_shift"], config["max_shift"]))
    return float(calculate_shift(tokens, config["base_image_seq_len"], config["max_image_seq_len"], config["base_shift"],
                                 config["max_shift"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cases = []
    for family, config in FAMILIES.items():
        for tokens in TOKENS[family]:
            for steps in STEPS[family]:
                scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
                mu = mu_for(family, tokens, steps)
                scheduler.set_timesteps(steps, sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
                sigmas, timesteps = scheduler.sigmas.numpy(), scheduler.timesteps.numpy()
                assert sigmas.dtype == np.float32 and timesteps.dtype == np.float32 and np.isfinite(sigmas).all()
                cases.append({"family": family, "tokens": tokens, "steps": steps,
                              "mu": mu, "shiftTerminal": config["shift_terminal"], "sigmaBits": bits(sigmas),
                              "timestepBits": bits(timesteps)})
    Path(args.out).write_text(json.dumps({
        "torch": torch.__version__, "numpy": np.__version__, "diffusers": diffusers.__version__,
        "note": "float32 bit patterns; mu is a float64; sigmas include the terminal 0",
        "cases": cases}, separators=(",", ":")) + "\n")
    print("wrote", args.out, len(cases), "cases")


if __name__ == "__main__":
    main()
