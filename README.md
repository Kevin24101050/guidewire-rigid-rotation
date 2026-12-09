# Guidewire Rigid-Torquer Hand Rotation (Isaac Sim / PhysX + Newton)

A streamlined, self-contained simulation repository for **contact-driven robotic hand rotation of a rigid torquer driving a full-length 384-segment dynamic guidewire** inside a vessel phantom.

Compared with earlier articulated-cap experiments, this repository treats the torquer (body + cap) as a **single rigid body** held in its tightened clamp state — eliminating cap-vs-body thread/unscrewing mechanics while preserving:

- **Real PhysX fingertip-to-torquer contact** (WuJi right hand thumb & index finger; no angular motor on the torquer).
- **Real finite static-friction jaw clamping** (`jaw_static_friction: true`) driving a full-length **384-element dynamic Newton guidewire** (no ideal wire attachment).
- **Single-stroke (`10°`) and multi-stroke regrasp (`60°`)** closed-loop rotation modes with per-finger contact force telemetry.
- **Dual-view Isaac RTX video replay** showing hand-to-torquer contact force (left) and guidewire tip motion in the transparent vessel (right).

## Environment

Validated on Linux `x86_64` with an NVIDIA RTX 4090 GPU (`environment.json`):
- Python 3.12
- Isaac Sim 6.2.0 / Isaac Lab 28.0.1 / PhysX 8.0.2
- Newton 1.6.1 / Warp 1.17.0

Install remaining Python dependencies inside the active Isaac Sim environment:

```bash
python -m pip install -r requirements.txt
python tools/check_environment.py
```

## Quick Start

### 1. Dry-run & Unit Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python run_lab.py --scenario hand_rotation --dry-run
python run_lab.py --scenario hand_rotation_60 --dry-run
```

### 2. Run 10° Single-Stroke Baseline

```bash
python run_lab.py --scenario hand_rotation --no-render
```

### 3. Run 60° Multi-Stroke Regrasp Rotation

```bash
python run_lab.py --scenario hand_rotation_60 --no-render
```

### 4. Render Dual-View Video (Hand Force + Guidewire Tip Motion)

After a run finishes under `runs/<run_dir>`, render both authoritative views and compose them with live force and angle curves:

```bash
# If running headless in a container, point Vulkan to your headless NVIDIA EGL ICD:
# export VK_ICD_FILENAMES=/path/to/nvidia_icd.json
PYTHONPATH=src python replay.py runs/<run_dir> --view hand
PYTHONPATH=src python replay.py runs/<run_dir> --view vessel
python tools/compose_force_and_tip_video.py runs/<run_dir>
```

Output video: `runs/<run_dir>/hand_force_and_tip_60deg.mp4`.

## Verified Results

| Scenario | Strokes | Torquer Angle | Wire Clamp Spin | Wire Distal Tip Spin | Hand Contact Force |
| --- | :---: | ---: | ---: | ---: | ---: |
| `hand_rotation` | 1 | `+10.01°` | `+10.00°` | `+8.12°` | `~0.51 N` |
| `hand_rotation_60` | 3 | `+61.5°` | `+60.0°` | `+55.3°` | `~1.0–1.5 N` |
