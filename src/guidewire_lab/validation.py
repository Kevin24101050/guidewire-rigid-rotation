"""CPU-only preflight checks for the supported axial delivery experiment."""
import math


def _number(mapping, key, *, positive=False):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{key} must be a finite number')
    if positive and value <= 0:
        raise ValueError(f'{key} must be positive')
    return value


def body_grasp_order(cfg):
    """Resolve the repeatable sequence of precomputed body grasp plans."""
    order=cfg.get('body_grasp_plan_order',['body','body_regrasp','body_m20'])
    allowed=('body','body_regrasp','body_m20')
    if not isinstance(order,list) or not 1<=len(order)<=6 or order[0]!='body' or any(name not in allowed for name in order):
        raise ValueError('Body grasp plan order must start with body and contain 1 to 6 supported plan names')
    return list(order)


def validate_config(cfg):
    """Reject invalid clocks and sequences before starting Isaac or CUDA."""
    if cfg.get('mode') != 'native_jaws' or not cfg.get('torquer_physical_jaws'):
        raise ValueError('This release supports native jaw contacts only')
    control = _number(cfg, 'control_hz', positive=True)
    wire = _number(cfg, 'wire_hz', positive=True)
    ratio = wire / control
    if not math.isfinite(ratio) or ratio < 2 or not math.isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-10) or round(ratio) % 2:
        raise ValueError('wire_hz/control_hz must be an even integer')
    iterations = cfg.get('solver_iterations')
    if type(iterations) is not int or iterations < 1:
        raise ValueError('solver_iterations must be a positive integer')
    duration = _number(cfg, 'duration_s', positive=True)
    scale = _number(cfg, 'motion_time_scale', positive=True) if 'motion_time_scale' in cfg else 1.0
    mu = _number(cfg, 'jaw_wire_mu')
    if mu < 0:
        raise ValueError('jaw_wire_mu must be nonnegative')
    if 'physx_solver_type' in cfg and (type(cfg['physx_solver_type']) is not int or cfg['physx_solver_type'] not in [0,1]):
        raise ValueError('physx_solver_type must be 0 (PGS) or 1 (TGS)')
    if 'solve_tool_contacts_last' in cfg and type(cfg['solve_tool_contacts_last']) is not bool:
        raise ValueError('solve_tool_contacts_last must be boolean')
    if 'jaw_contact_pair_mu' in cfg:
        raise ValueError('jaw_contact_pair_mu is unsupported; Newton mixes wire and jaw shape friction geometrically. Set jaw_wire_mu.')
    if 'wire_friction_epsilon_m_s' in cfg:
        _number(cfg,'wire_friction_epsilon_m_s',positive=True)
    if 'jaw_static_friction' in cfg and type(cfg['jaw_static_friction']) is not bool:
        raise ValueError('jaw_static_friction must be boolean')
    if cfg.get('jaw_static_friction') and (cfg.get('wire_backend')!='chain' or cfg.get('rigid_contact_hard') or cfg.get('wire_solver_mode')=='compliant'):
        raise ValueError('Static jaw friction requires the chain backend and soft normal contacts')
    if cfg.get('operation') == 'hand_bimanual_rolling' and 'delivery_sequence' not in cfg:
        if _number(cfg, 'jaw_tighten_angle_rad') >= 0:
            raise ValueError('jaw_tighten_angle_rad must be negative')
        _number(cfg, 'jaw_tighten_end_s', positive=True)
        return
    seq = cfg.get('delivery_sequence')
    if not isinstance(seq, dict):
        raise ValueError('delivery_sequence must be an object')
    _number(seq, 'advance_m', positive=True)
    if _number(seq, 'tighten_angle_rad') >= 0:
        raise ValueError('tighten_angle_rad must be negative (fully open is zero)')
    keys = ['tighten_end_s', 'advance_start_s', 'advance_end_s', 'release_s',
            'unscrew_end_s', 'retract_start_s', 'retract_end_s']
    a, b, c, d, e, f, g = [_number(seq, key) for key in keys]
    if cfg.get('operation') in ('hand_rotation','hand_cap_sequence'):
        substeps=cfg.get('physx_substeps',1)
        multi_stroke=cfg['operation']=='hand_rotation' and cfg.get('hand_stroke_degrees') is not None
        maximum_angle=360 if multi_stroke else (90 if cfg['operation']=='hand_cap_sequence' else 30)
        if duration<9 or not 0<abs(_number(cfg,'hand_rotation_degrees'))<=maximum_angle or _number(cfg,'hand_tool_mu')<0:
            raise ValueError('Hand rotation requires >=9 s, 0<|angle|<=30 degrees and nonnegative exterior friction')
        if type(substeps) is not int or substeps<1 or not cfg.get('hands') or not cfg.get('workbench'):
            raise ValueError('Hand rotation requires positive integer PhysX substeps and the complete hand workbench')
        if cfg['operation']=='hand_rotation':
            orbit=_number(cfg,'hand_max_orbit_degrees',positive=True)
            if multi_stroke:
                stroke=_number(cfg,'hand_stroke_degrees',positive=True)
                if not stroke<=orbit<=30:
                    raise ValueError('Multi-stroke hand orbit range must cover hand_stroke_degrees and remain within 30 degrees')
            elif not abs(cfg['hand_rotation_degrees'])<=orbit<=30:
                raise ValueError('Hand orbit range must cover the requested angle and remain within 30 degrees')
        if cfg['operation']=='hand_cap_sequence':
            from .task_tolerances import task_tolerances
            task_tolerances(cfg)
            body_grasp_order(cfg)
            for key in ('unrestricted_demo','cap_balanced_loading','cap_helical_feed','abort_on_cap_hold_error','initial_grasp_force_feedback','native_cap_friction_updates'):
                if key in cfg and type(cfg[key]) is not bool:
                    raise ValueError(f'{key} must be boolean')
            if cfg.get('initial_grasp_force_feedback') and not cfg.get('regrasp_force_feedback'):
                raise ValueError('Initial grasp force feedback requires fingertip force feedback')
            if 'cap_turn_duration_s' in cfg and not 1<=_number(cfg,'cap_turn_duration_s')<=4:
                raise ValueError('Cap turn duration must be between 1 and 4 seconds')
            if 'adaptive_body_strokes' in cfg and type(cfg['adaptive_body_strokes']) is not bool:
                raise ValueError('adaptive_body_strokes must be boolean')
            if cfg.get('adaptive_body_strokes') and not cfg.get('regrasp_force_feedback'):
                raise ValueError('Adaptive body strokes require fingertip force feedback')
            if 'body_turn_duration_s' in cfg and not 1<=_number(cfg,'body_turn_duration_s')<=4:
                raise ValueError('Body turn duration must be between 1 and 4 seconds')
            if 'body_turn_min_force_N' in cfg and not 0<=_number(cfg,'body_turn_min_force_N')<cfg.get('regrasp_finger_force_N',.35):
                raise ValueError('Body turn minimum force must be nonnegative and below the finger force target')
            if 'body_stroke_degrees' in cfg and not 5<=_number(cfg,'body_stroke_degrees')<=20:
                raise ValueError('Body stroke must be between 5 and 20 degrees')
            if 'body_regrasp_orbit_degrees' in cfg and not 5<=_number(cfg,'body_regrasp_orbit_degrees')<=30:
                raise ValueError('Regrasp orbit must be between 5 and 30 degrees')
            for key in ['tool_position_iterations','tool_velocity_iterations','robot_position_iterations','robot_velocity_iterations']:
                if key in cfg and (type(cfg[key]) is not int or not 1<=cfg[key]<=255):
                    raise ValueError('Articulation iterations must be integers in [1, 255]')
            if 'regrasp_force_feedback' in cfg and type(cfg['regrasp_force_feedback']) is not bool:
                raise ValueError('regrasp_force_feedback must be boolean')
            if 'regrasp_balanced_loading' in cfg and type(cfg['regrasp_balanced_loading']) is not bool:
                raise ValueError('regrasp_balanced_loading must be boolean')
            if 'body_regrasp_pinch_degrees' in cfg and abs(_number(cfg,'body_regrasp_pinch_degrees'))>30:
                raise ValueError('Body regrasp pinch angle must be within 30 degrees')
            if 'body_grasp_tip_tolerance_m' in cfg and not 0<_number(cfg,'body_grasp_tip_tolerance_m')<=.0005:
                raise ValueError('Body grasp tip tolerance must be in (0, 0.5 mm]')
            if 'regrasp_close_s' in cfg and not .5<=_number(cfg,'regrasp_close_s')<=6.:
                raise ValueError('Regrasp closure must take 0.5 to 6 seconds')
            if 'regrasp_finger_force_N' in cfg and not .15<_number(cfg,'regrasp_finger_force_N')<.6:
                raise ValueError('Regrasp finger force must be inside the 0.15 to 0.6 N acceptance band')
            if not math.isclose(cfg['hand_rotation_degrees'],60.,abs_tol=1e-9):
                raise ValueError('The hand cap sequence currently validates the positive 60-degree task only')
            if duration<20 or not 0<_number(cfg,'hand_retract_m',positive=True)<=.1:
                raise ValueError('Hand cap sequence requires >=20 s and withdrawal up to 0.1 m')
            _number(cfg,'thread_axial_stiffness_N_m',positive=True)
            if not 0<_number(cfg,'passive_thread_mu')<=2:
                raise ValueError('Passive thread friction must be in (0, 2]')
            if _number(cfg,'passive_rail_friction_N')<0:
                raise ValueError('Passive bearing friction must be nonnegative')
            if _number(cfg,'passive_rail_spin_friction_Nm')<0 or abs(_number(cfg,'initial_tool_roll_degrees'))>180:
                raise ValueError('Invalid passive bearing drag or initial tool phase')
            fps=_number(cfg,'video_fps',positive=True)
            if type(cfg['video_fps']) is not int or not math.isclose(control/fps,round(control/fps),abs_tol=1e-10):
                raise ValueError('Recorded video frame rate must be an integer divisor of control_hz')
            from .assets import ROOT
            initial=cfg.get('initial_loaded_wire_state')
            if not isinstance(initial,str) or not (ROOT/initial).resolve().is_relative_to(ROOT) or not (ROOT/initial).is_file():
                raise ValueError('Missing or invalid already-loaded initial rod state')
            if not cfg.get('record_states'):
                raise ValueError('Hand cap sequence must record states for video verification')
            if cfg.get('render_enabled') or cfg.get('implicit_wire_inertia'):
                raise ValueError('Hand cap sequence records authoritative states for offline rendering and requires physical split inertias')
        if cfg.get('render_enabled') and not cfg.get('separate_display'):
            raise ValueError('Hand rotation requires an independent renderer or --no-render')
    elif not (0 < a <= b < c < d < e <= f < g <= duration / scale):
        raise ValueError('delivery_sequence must tighten, advance, hold, fully open, and then retract within duration_s')
    if (d - c) * scale < 1 / control - 1e-10:
        raise ValueError('delivery_sequence must include at least one control frame in HOLD')
    if cfg.get('render_enabled'):
        render = _number(cfg, 'render_hz', positive=True)
        capture = _number(cfg, 'capture_hz', positive=True)
        if render > control or not math.isclose(control / render, round(control / render), rel_tol=0, abs_tol=1e-10):
            raise ValueError('render_hz must divide control_hz')
        if capture > render or not math.isclose(render / capture, round(render / capture), rel_tol=0, abs_tol=1e-10):
            raise ValueError('capture_hz must divide render_hz')
        resolution = cfg.get('render_resolution')
        if not isinstance(resolution, list) or len(resolution) != 2 or any(type(v) is not int or v <= 0 for v in resolution):
            raise ValueError('render_resolution must contain two positive integers')
