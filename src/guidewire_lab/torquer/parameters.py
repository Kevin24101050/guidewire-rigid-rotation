"""Unchanged authored torquer aggregate; no old contact runtime or builder."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
def load_parameters(path=None):
    return json.loads(Path(path or ROOT/'assets/current/torquer_parameters.json').read_text())
