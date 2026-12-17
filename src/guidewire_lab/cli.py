"""Run the current Isaac/PhysX + Newton jaw-contact experiment."""
import argparse
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from .assets import ROOT, load_assets
from .validation import validate_config


def load_config(name, seen=()):
    if name in seen:
        raise ValueError('Scenario inheritance cycle: ' + name)
    path = ROOT / 'configs' / (name + '.json')
    if path.resolve().parent != (ROOT / 'configs').resolve():
        raise ValueError('Invalid scenario name')
    child = json.loads(path.read_text(encoding='utf-8'))
    parent = child.pop('extends', None)
    return dict(load_config(parent, seen + (name,)) if parent else {}, **child)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', default='realtime', choices=['delivery', 'hand_rotation', 'hand_rotation_60', 'hand_rolling_60', 'lag_and_whip','hand_rolling_lag_whip','photo2_vessel_test', 'hand_rotation_free_wire', 'hand_delivery_rail', 'hand_delivery_free', 'hand_bimanual_rolling_60', 'hand_bimanual_rolling_60_clean'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args(argv)
    cfg = load_config(args.scenario)
    if args.no_render:
        cfg.update(render_enabled=False, separate_display=False)
    validate_config(cfg)
    assets = load_assets()
    for name, path in assets.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing asset {name}: {path}')
    if args.dry_run:
        print(json.dumps(dict(config=cfg, assets={k: str(v) for k, v in assets.items()}), indent=2))
        return 0
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA CUDA device unavailable; use --dry-run for configuration checks')
    out = ROOT / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '_' + args.scenario)
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'implementation_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / 'src').rglob('*.py'))}, indent=2))
    before = hashlib.sha256(assets['scene'].read_bytes()).hexdigest()
    report = dict(passed=False, scenario=args.scenario, output_dir=str(out))
    app = None
    saved = sys.argv
    sys.argv = [sys.argv[0]]
    try:
        from isaacsim import SimulationApp
        import isaacsim
        resolution = cfg.get('render_resolution', [800, 448])
        app = SimulationApp(dict(headless=True, hide_ui=True, renderer='RayTracedLighting', width=resolution[0], height=resolution[1]),
            experience=str(Path(isaacsim.__file__).parent / 'apps/isaacsim.exp.base.python.kit'))
        from .isaac_jaw_bench import run
        report.update(run(app, cfg, assets, out))
        if cfg.get('unrestricted_demo'):
            report.update(acceptance_enforced=False,demonstration_completed=bool((report.get('hand_rotation') or {}).get('checks',{}).get('sequence_completed')),passed=False)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        try:
            from .native_jaw_transport import close_displays
            close_displays()
        except Exception as exc:
            report.update(display_cleanup_error=repr(exc), passed=False)
        report['source_scene_unchanged'] = hashlib.sha256(assets['scene'].read_bytes()).hexdigest() == before
        report['mujoco_imported'] = 'mujoco' in sys.modules
        if not report['source_scene_unchanged'] or report['mujoco_imported']:
            report['passed'] = False
        (out / 'report.json').write_text(json.dumps(report, indent=2))
        sys.argv = saved
        print('GUIDEWIRE_RUN_RESULT ' + json.dumps(dict(passed=report['passed'], output_dir=str(out), error=report.get('error'))), flush=True)
    if app:
        app.close()
    if cfg.get('unrestricted_demo') and report.get('demonstration_completed') and not report.get('error'):return 0
    return 0 if report['passed'] else 1
