"""Authoritative current long-bench route, independent of historical runtimes."""
from pathlib import Path
import numpy as np
from .material import segment_lengths
DATA=Path(__file__).resolve().parents[3]/'assets/current/long_bench_route.npz'
def initial_route():
    with np.load(DATA,allow_pickle=False) as saved:
        h=segment_lengths()
        if not np.array_equal(saved['segment_lengths_m'],h):
            raise ValueError('Stored placement requires the current material discretization')
        return saved['points_world_m'].copy()
