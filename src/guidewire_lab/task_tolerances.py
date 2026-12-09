"""Explicit task error limits; report the active acceptance standard."""
import math


def task_tolerances(cfg):
    scale = cfg.get('task_tolerance_scale', 1.)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 1. <= scale <= 2.:
        raise ValueError('task_tolerance_scale must be finite and between 1 and 2')
    tracking = cfg.get("task_tracking_angle_degrees", .5 * scale)
    if isinstance(tracking, bool) or not isinstance(tracking, (int, float)) or not math.isfinite(tracking) or tracking <= 0.:
        raise ValueError("task_tracking_angle_degrees must be finite and positive")
    return dict(scale=float(scale), thread_error_m=1e-5 * scale,
                cap_hold_degrees=float(tracking), regrasp_drift_degrees=float(tracking),
                wire_tracking_degrees=float(tracking), body_hold_degrees=2. * scale,
                body_rotation_error_degrees=5. * scale,
                retract_tip_motion_m=.0001 * scale, retract_distance_error_m=.005 * scale)
