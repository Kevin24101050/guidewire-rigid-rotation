#!/usr/bin/env python3
"""Single entry point; use the project's Isaac Sim interpreter."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from guidewire_lab.cli import main
if __name__=='__main__':raise SystemExit(main())
