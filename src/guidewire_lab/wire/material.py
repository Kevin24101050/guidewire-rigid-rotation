"""SI composite-section mechanics; independent of Warp/Newton and scene assets.

The shaft EI target is a same-class experimental prior, not RF*GA35183M
calibration. The inferred diameter is an equivalent bonded circular core.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get('GUIDEWIRE_CONFIG', Path(__file__).resolve().parents[3] / 'assets' / 'current' / 'material_config.json'))
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))


def validate_config(config):
    length, od = config['length_m'], config['outer_diameter_m']
    if not (length > 0 and 0 < od < length):
        raise ValueError('Invalid length/outer diameter in SI')
    for name in ('core', 'jacket'):
        c = config[name]
        if not (c['E_Pa'] > 0 and c['density_kg_m3'] > 0 and -1 < c['nu'] < .5):
            raise ValueError('Invalid elastic material: ' + name)
    d = config['core_diameter_profile']
    if not (0 < d['tip_end_m'] <= d['tip_base_m'] < od
            and 0 < d['transition_start_s_m'] < d['tip_start_s_m'] < length):
        raise ValueError('Invalid tapered core profile')
    if not np.isclose(length - d['tip_start_s_m'], config['flexible_tip_length_m']):
        raise ValueError('Flexible tip and material coordinates disagree')
    if any(k in config['solver'] for k in ('axial_rigidity_cap_N', 'shear_rigidity_cap_N')):
        raise ValueError('Physical-rigidity mode forbids artificial EA/kGA caps')


validate_config(CONFIG)


def config_sha256():
    return hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def shaft_core_diameter():
    """Infer an equivalent core diameter from the measured same-class shaft EI."""
    c, j = CONFIG['core'], CONFIG['jacket']
    target = CONFIG['shaft_reference']['EI_Nm2']
    outer = CONFIG['outer_diameter_m']
    d4 = (64 * target / np.pi - j['E_Pa'] * outer**4) / (c['E_Pa'] - j['E_Pa'])
    if not 0 < d4 < outer**4:
        raise ValueError('Shaft EI target cannot be represented by this composite')
    return d4**.25


def section(s, scale=1.0, uniform=False):
    """Bonded circular-section EA, kGA, EI, GJ and mass per length in SI.

    No stiffness clipping or global mass scaling is performed. Tungsten loading
    is unresolved: jacket density and modulus are explicitly surrogate values.
    """
    s = np.asarray(s, dtype=float)
    if not np.isfinite(s).all() or np.any(s < -1e-12) or np.any(s > CONFIG['length_m'] + 1e-12):
        raise ValueError('Material coordinate outside the guidewire')
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Modulus scale must be positive')
    d = CONFIG['core_diameter_profile']
    shaft = shaft_core_diameter()
    diameter = np.interp(s, [0, d['transition_start_s_m'], d['tip_start_s_m'], CONFIG['length_m']],
                         [shaft, shaft, d['tip_base_m'], d['tip_end_m']])
    if uniform:
        diameter = np.full_like(s, shaft)
    ro, rc = CONFIG['outer_diameter_m'] / 2, diameter / 2
    ac, aj = np.pi * rc**2, np.pi * (ro**2 - rc**2)
    ic, ij = np.pi * rc**4 / 4, np.pi * (ro**4 - rc**4) / 4
    c, j = CONFIG['core'], CONFIG['jacket']
    ec, ej = c['E_Pa'] * scale, j['E_Pa'] * scale
    gc, gj = ec / (2 * (1 + c['nu'])), ej / (2 * (1 + j['nu']))
    return {
        'core_diameter_m': diameter,
        'EA_N': ec * ac + ej * aj,
        'kGA_N': CONFIG['shear_correction'] * (gc * ac + gj * aj),
        'EI_Nm2': ec * ic + ej * ij,
        'GJ_Nm2': 2 * (gc * ic + gj * ij),
        'linear_density_kg_m': c['density_kg_m3'] * ac + j['density_kg_m3'] * aj,
        'polar_mass_per_length_kg_m': .5 * (c['density_kg_m3'] * ac * rc**2
            + j['density_kg_m3'] * aj * (ro**2 + rc**2)),
    }


def integrate_compliance(start, end, key, *, scale=1., uniform=False, lever_end=None):
    """Gauss integration of 1/rigidity, optionally weighted by the squared lever.

    Split at taper boundaries so quadrature never smooths over a section kink.
    Works on scalar intervals or arrays of intervals.
    """
    start, end = np.broadcast_arrays(np.asarray(start, float), np.asarray(end, float))
    if np.any(end <= start):
        raise ValueError('Compliance interval must have positive length')
    d = CONFIG['core_diameter_profile']
    cuts = [0., d['transition_start_s_m'], d['tip_start_s_m'], CONFIG['length_m']]
    x, weights = np.polynomial.legendre.leggauss(12)
    total = np.zeros_like(start)
    for a, b in zip(cuts[:-1], cuts[1:]):
        lo, hi = np.maximum(start, a), np.minimum(end, b)
        span = np.maximum(hi - lo, 0.)
        coords = np.clip(lo[..., None] + (x + 1) * span[..., None] / 2, 0, CONFIG['length_m'])
        values = 1 / section(coords, scale=scale, uniform=uniform)[key]
        if lever_end is not None:
            values = values * (lever_end - coords)**2
        total += span / 2 * np.sum(weights * values, axis=-1)
    return total


def segment_lengths():
    """Resolve the soft tip at 1 mm; land exactly on section boundaries."""
    d, mesh = CONFIG['core_diameter_profile'], CONFIG['discretization']
    bounds = [0., d['transition_start_s_m'], d['tip_start_s_m'], CONFIG['length_m']]
    steps = [mesh['shaft_step_m'], mesh['transition_step_m'], mesh['tip_step_m']]
    return np.concatenate([np.full(int(np.ceil((b-a)/h-1e-10)), (b-a)/int(np.ceil((b-a)/h-1e-10)))
                           for a, b, h in zip(bounds[:-1], bounds[1:], steps)])


def rest_points(h):
    """Straight shaft and distributed angled tip; rest shape is not placement."""
    h = np.asarray(h, float)
    s = np.r_[0., np.cumsum(h)]
    mid = (s[:-1] + s[1:]) / 2
    tip = CONFIG['core_diameter_profile']['tip_start_s_m']
    angle = np.deg2rad(CONFIG['rest_tip_angle_deg']) * np.clip(
        (mid-tip) / CONFIG['flexible_tip_length_m'], 0, 1)
    return np.vstack([np.zeros(3), np.cumsum(np.c_[np.cos(angle), np.sin(angle), np.zeros(len(h))]
                                           * h[:, None], axis=0)])


def write_parameters(output_dir=ROOT):
    h = segment_lengths(); ends = np.cumsum(h); sec = section(ends-h/2)
    report = {
        'config_sha256': config_sha256(), 'calibration': CONFIG['calibration'],
        'model_version': CONFIG['name'], 'segment_count': len(h),
        'material_length_m': float(h.sum()),
        'equivalent_shaft_core_diameter_m': shaft_core_diameter(),
        'derived_section_ranges_SI': {k: [float(np.min(v)), float(np.max(v))] for k,v in sec.items()},
        'total_mass_kg_surrogate': float(np.sum(sec['linear_density_kg_m']*h)),
        'artificial_EA_kGA_cap_applied': False,
        'runtime_axial_shear_law': CONFIG['solver']['rod_formulation'],
        'finite_axial_shear_compliance_simulated': CONFIG['solver']['rod_formulation'] != 'kirchhoff',
        'nonlinear_superelasticity_implemented': False,
        'product_calibrated': False,
    }
    dest=Path(output_dir);dest.mkdir(parents=True,exist_ok=True)
    (dest/'guidewire_mechanics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(write_parameters(), indent=2))
