"""Reproduce the reference tables from an upstream Git checkout, without running PreGAN+."""
import csv
import hashlib
import io
import subprocess
import sys
from pathlib import Path

import numpy as np

REVISION = "7bdc765ac95da5232ed6c6834a5d8f2a3b68e5ff"
FOLDER = Path(__file__).resolve().parent


def export(repo):
    hashes = []
    for name, shape in [('time', (202, 48)), ('schedule', (202, 16, 16))]:
        path = f'recovery/PreGANSrc/data/framework/{name}_series.npy'
        raw = subprocess.check_output(['git', '-C', repo, 'show', f'{REVISION}:{path}'])
        hashes.append(f'{hashlib.sha256(raw).hexdigest()}  {path}')
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if arr.shape != shape or arr[0].any() or not np.isfinite(arr).all():
            raise ValueError(f'Unexpected upstream trace: {path}')
        with (FOLDER / f'{name}_series.csv').open('w', newline='') as f:
            rows = csv.writer(f, lineterminator='\n')
            labels = (['host_index', 'cpu', 'ram', 'disk'] if name == 'time' else
                      ['container_index'] + [f'host_{i}' for i in range(16)])
            rows.writerow(['source_row', 'initialization', *labels])
            for t, sample in enumerate(arr):
                for i, values in enumerate(sample.reshape(16, -1)):
                    rows.writerow([t, int(t == 0), i, *values])
    path = 'scheduler/BaGTI/datasets/framework/energy_latency_16_scheduling.csv'
    raw = subprocess.check_output(['git', '-C', repo, 'show', f'{REVISION}:{path}'])
    hashes.append(f'{hashlib.sha256(raw).hexdigest()}  {path}')
    data = np.loadtxt(io.BytesIO(raw), delimiter=',')
    if data.shape != (200, 50) or not np.isfinite(data).all():
        raise ValueError('Unexpected scheduling dataset')
    (FOLDER / 'energy_latency_16_scheduling.csv').write_bytes(raw)
    with (FOLDER / 'interval_audit.csv').open('w', newline='') as f:
        rows = csv.writer(f, lineterminator='\n')
        rows.writerow(['source_line', 'energy_raw', 'response_raw', 'response_flag'])
        for i, (energy, response) in enumerate(data[:, -2:], 1):
            flag = 'invalid_negative' if response < 0 else 'zero_check_completions' if response == 0 else 'positive'
            rows.writerow([i, energy, response, flag])
    (FOLDER / 'SHA256SUMS').write_text('\n'.join(hashes) + '\n')


if __name__ == '__main__':
    export(sys.argv[1])
