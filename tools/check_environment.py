"""Check the exact tested Python dependencies and NVIDIA CUDA availability."""
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

required = json.loads((Path(__file__).resolve().parents[1] / 'environment.json').read_text())
failures = []
if sys.version_info[:2] != (3, 12):
    failures.append('Python 3.12 is required')
for name, expected in required['packages'].items():
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError:
        actual = 'missing'
    print(f'{name}: {actual} (tested: {expected})')
    if actual != expected:
        failures.append(f'{name}: version differs from the tested environment')
try:
    import torch
    if not torch.cuda.is_available():
        failures.append('NVIDIA CUDA device unavailable; GPU simulation/rendering cannot run')
except ImportError:
    failures.append('Isaac-compatible PyTorch is missing')
for failure in failures:
    print('CHECK:', failure)
raise SystemExit(1 if failures else 0)
