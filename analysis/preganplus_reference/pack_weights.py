"""Rebuild the tensor-only Docker model from the pinned PreGAN+ Git objects.

Requires NumPy 2 and PyTorch >=2.6 for the restricted checkpoint reader.
No upstream code is executed. The runtime only needs the packaged .npz.
"""
import hashlib
import io
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

REVISION = "7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff"
BASE = "recovery/PreGANSrc/checkpointsplus/simulator_"
SOURCES = {
    "gobi": ("scheduler/BaGTI/checkpoints/energy_latency_16_Trained.ckpt",
             "43574c7d2a3884cc1adbab5fd2166c7473476aa0e5fb500a59b383a9cec5a596"),
    "transformer": (BASE + "Transformer_16.ckpt",
                    "dbbcd09e3626213e4fe299befdae278edd68dd788ad36187d9546d18adb2936e"),
    "generator": (BASE + "Gen_16.ckpt",
                  "2a794ff28117725fcd170a2aaefcfe2be0b01a7357bd818cef7d002954e253e0"),
    "discriminator": (BASE + "Disc_16.ckpt",
                      "1e8b4b959f086368d9d624165e56d0f217b26032e5268e1be1e9c93a36d2f112"),
    "scale": ("recovery/PreGANSrc/data/simulator/time_series.npy",
              "38b8c283c6bbeca82216c956f428a57606ca6fc501221bc90cc08464e2f528bc"),
}


def pack(repo, output):
    tensors = {}
    for name, (path, digest) in SOURCES.items():
        raw = subprocess.check_output(["git", "-C", repo, "show", f"{REVISION}:{path}"])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected {path}")
        if name == "scale":
            tensors[name] = np.load(io.BytesIO(raw), allow_pickle=False).max(0) + 1e-8
            continue
        with torch.serialization.safe_globals([
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
            type(np.dtype("float64")), type(np.dtype("float32"))
        ]):
            data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        for k, tensor in data["model_state_dict"].items():
            tensors[f"{name}.{k}"] = tensor.numpy()
    np.savez_compressed(output, **tensors)
    print(hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    pack(sys.argv[1], Path(sys.argv[2]))
