# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Generated from Newton 1.6.1 rigid_vbd_kernels; see tools/generate_native_rod_fp64.py.
# Mathematical coefficients are unchanged; floating point types are explicit double.
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import *
from newton._src.solvers.vbd.rigid_vbd_kernels import _zero_force_hessian
@wp.func
def _compliant_alm_coefficients_fp64(material_k: wp.float64, rho: wp.float64):
    """Return stable ``(s, k_eff, a)`` coefficients for compliant ALM.

    ``s=K/(K+rho)``, ``a=rho/(K+rho)``, ``k_eff=K*a``, branched to preserve
    whichever of ``s`` and ``a`` is small. A nonpositive input retires the row:
    ``a=1``, not the ``rho -> 0`` limit, lets the ascent clear its dual too.
    """
    if material_k <= wp.float64(0.0) or rho <= wp.float64(0.0):
        return (wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
    if material_k >= rho:
        r = rho / material_k
        s = wp.float64(1.0) / (wp.float64(1.0) + r)
        return (s, rho * s, r * s)
    r = material_k / rho
    a = wp.float64(1.0) / (wp.float64(1.0) + r)
    return (r * a, material_k * a, a)

@wp.func
def _material_force_terms_fp64(rho: wp.float64, material_k: wp.float64, dual: Any, use_compliant_alm: int):
    """Return the ``(k, lam_eff)`` pair of a row force ``k*C + lam_eff``.

    Compliant ALM gives ``(k_eff, s*dual)``, legacy ``(rho, dual)``. Coulomb
    tangents bypass this: their dual is not scaled by ``s``.
    """
    if use_compliant_alm == 1:
        s, k_eff, _a = _compliant_alm_coefficients_fp64(material_k, rho)
        return (k_eff, dual * s)
    return (rho, dual)

@wp.func
def _quat_rotate_local_z_fp64(q: wp.quatd) -> wp.vec3d:
    """Rotate local +Z by a unit quaternion; the third rotation-matrix column."""
    x = q[0]
    y = q[1]
    z = q[2]
    w = q[3]
    return wp.vec3d(wp.float64(2.0) * (x * z + y * w), wp.float64(2.0) * (y * z - x * w), wp.float64(1.0) - wp.float64(2.0) * (x * x + y * y))

@wp.func
def _quat_rotate_local_x_fp64(q: wp.quatd) -> wp.vec3d:
    """Rotate local +X by a unit quaternion; the first rotation-matrix column."""
    x = q[0]
    y = q[1]
    z = q[2]
    w = q[3]
    return wp.vec3d(wp.float64(1.0) - wp.float64(2.0) * (y * y + z * z), wp.float64(2.0) * (x * y + z * w), wp.float64(2.0) * (x * z - y * w))

@wp.func
def _normalize_with_fallback_fp64(v: wp.vec3d, fallback: wp.vec3d) -> wp.vec3d:
    """Normalize v, then fallback, with a final fixed axis if both are tiny."""
    v_len = wp.length(v)
    if v_len > wp.float64(1e-09):
        return v / v_len
    fb_len = wp.length(fallback)
    if fb_len > wp.float64(1e-09):
        return fallback / fb_len
    return wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))

@wp.func
def _project_perp_fp64(v: wp.vec3d, axis: wp.vec3d) -> wp.vec3d:
    """Project v onto the plane orthogonal to an already-unit axis."""
    return v - axis * wp.dot(v, axis)

@wp.func
def _perpendicular_axis_with_fallback_fp64(axis: wp.vec3d, preferred: wp.vec3d) -> wp.vec3d:
    """Return a unit vector perpendicular to axis, preferring preferred when possible."""
    axis = _normalize_with_fallback_fp64(axis, wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)))
    perp = _project_perp_fp64(preferred, axis)
    perp_len = wp.length(perp)
    if perp_len > wp.float64(1e-09):
        return perp / perp_len
    alt = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    if wp.abs(axis[0]) > wp.float64(0.9):
        alt = wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
    return _normalize_with_fallback_fp64(_project_perp_fp64(alt, axis), wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)))

@wp.func
def _bishop_transport_quat_fp64(t0: wp.vec3d, t1: wp.vec3d, fallback_axis: wp.vec3d) -> wp.quatd:
    """Minimal no-twist rotation that transports unit tangent t0 to unit tangent t1."""
    c = wp.clamp(wp.dot(t0, t1), -wp.float64(1.0), wp.float64(1.0))
    v = wp.cross(t0, t1)
    s = wp.length(v)
    if s > wp.float64(1e-07):
        return wp.quat_from_axis_angle(v / s, wp.atan2(s, c))
    if c > wp.float64(0.0):
        return wp.quat_identity(dtype=wp.float64)
    axis = _perpendicular_axis_with_fallback_fp64(t0, fallback_axis)
    return wp.quat_from_axis_angle(axis, wp.float64(3.141592653589793))

@wp.func
def _finite_curvature_binormal_fp64(t0: wp.vec3d, t1: wp.vec3d, fallback_axis: wp.vec3d) -> wp.vec3d:
    """Capped DER finite curvature binormal with a true-fold fallback."""
    tangent_dot = wp.clamp(wp.dot(t0, t1), -wp.float64(1.0), wp.float64(1.0))
    tangent_cross = wp.cross(t0, t1)
    denom = wp.float64(1.0) + tangent_dot
    cross_sq = wp.dot(tangent_cross, tangent_cross)
    if denom <= wp.float64(1e-12) and cross_sq <= wp.float64(1e-12):
        axis = _perpendicular_axis_with_fallback_fp64(t0, fallback_axis)
        return wp.float64(20.0) * axis
    kb = wp.float64(2.0) / wp.max(wp.float64(1e-12), denom) * tangent_cross
    kb_len = wp.length(kb)
    if kb_len > wp.float64(20.0):
        kb = wp.float64(20.0) / kb_len * kb
    return kb

@wp.func
def _transport_material_axis_fp64(t0: wp.vec3d, t1: wp.vec3d, m0: wp.vec3d, fallback_axis: wp.vec3d) -> wp.vec3d:
    """Parallel-transport a material normal from tangent t0 to tangent t1."""
    c = wp.clamp(wp.dot(t0, t1), -wp.float64(1.0), wp.float64(1.0))
    denom = wp.float64(1.0) + c
    if denom > wp.float64(1e-08):
        w = t0 + t1
        transported = m0 - wp.dot(m0, t1) / denom * w
        return _normalize_with_fallback_fp64(transported, fallback_axis)
    B = _bishop_transport_quat_fp64(t0, t1, fallback_axis)
    return _normalize_with_fallback_fp64(wp.quat_rotate(B, m0), fallback_axis)

@wp.func
def _transported_twist_angle_from_material_axes_fp64(t0: wp.vec3d, t1: wp.vec3d, m0: wp.vec3d, m1: wp.vec3d, fallback_axis: wp.vec3d) -> wp.float64:
    """Signed twist from transported parent material normal to child material normal."""
    m0_transport = _transport_material_axis_fp64(t0, t1, m0, fallback_axis)
    sin_theta = wp.dot(t1, wp.cross(m0_transport, m1))
    cos_theta = wp.dot(m0_transport, m1)
    return wp.atan2(sin_theta, cos_theta)

@wp.struct
class RodBendTwistMeasure_fp64:
    """Live bend/twist geometry for one rod joint.

    Measured once per force/Hessian evaluation and reused by the residual and
    analytic Jacobian columns.
    """
    t0: wp.vec3d
    t1: wp.vec3d
    m0: wp.vec3d
    m1: wp.vec3d
    kb_world: wp.vec3d
    twist: wp.float64

@wp.func
def _measure_rod_bend_twist_z_fp64(q_wp: wp.quatd, q_wc: wp.quatd) -> RodBendTwistMeasure_fp64:
    """Measure bend/twist for SolverVBD rod joints whose material tangent is local +Z.

    The fixed rod material basis is local ``+X, +Y, +Z``.
    SolverVBD keeps body rotations normalized, so rotated basis axes are already
    orthonormal.
    """
    t0 = _quat_rotate_local_z_fp64(q_wp)
    t1 = _quat_rotate_local_z_fp64(q_wc)
    m0 = _quat_rotate_local_x_fp64(q_wp)
    m1 = _quat_rotate_local_x_fp64(q_wc)
    measure = RodBendTwistMeasure_fp64()
    measure.t0 = t0
    measure.t1 = t1
    measure.m0 = m0
    measure.m1 = m1
    measure.twist = _transported_twist_angle_from_material_axes_fp64(t0, t1, m0, m1, m0)
    measure.kb_world = _finite_curvature_binormal_fp64(t0, t1, m0)
    return measure

@wp.func
def _transported_twist_angle_derivative_from_measure_fp64(measure: RodBendTwistMeasure_fp64, omega_world: wp.vec3d, is_parent: bool) -> wp.float64:
    """Directional derivative of transported twist for one endpoint rotation.

    Linear in the infinitesimal world-space rotation ``omega_world``; frames
    are read from ``measure``.
    """
    t0 = measure.t0
    t1 = measure.t1
    m0 = measure.m0
    m1 = measure.m1
    dt0 = wp.vec3d(wp.float64(0.0))
    dt1 = wp.vec3d(wp.float64(0.0))
    dm0 = wp.vec3d(wp.float64(0.0))
    dm1 = wp.vec3d(wp.float64(0.0))
    if is_parent:
        dt0 = wp.cross(omega_world, t0)
        dm0 = wp.cross(omega_world, m0)
    else:
        dt1 = wp.cross(omega_world, t1)
        dm1 = wp.cross(omega_world, m1)
    c = wp.clamp(wp.dot(t0, t1), -wp.float64(1.0), wp.float64(1.0))
    denom = wp.float64(1.0) + c
    if denom <= wp.float64(1e-08):
        if is_parent:
            return -wp.dot(omega_world, t0)
        return wp.dot(omega_world, t1)
    w = t0 + t1
    n = wp.dot(m0, t1)
    scale = n / denom
    m0_transport_raw = m0 - scale * w
    m0_transport = _normalize_with_fallback_fp64(m0_transport_raw, m0)
    ddenom = wp.dot(dt0, t1) + wp.dot(t0, dt1)
    dn = wp.dot(dm0, t1) + wp.dot(m0, dt1)
    dscale = (dn * denom - n * ddenom) / (denom * denom)
    dm0_transport_raw = dm0 - dscale * w - scale * (dt0 + dt1)
    raw_len = wp.length(m0_transport_raw)
    dm0_transport = wp.vec3d(wp.float64(0.0))
    if raw_len > wp.float64(1e-09):
        inv_len = wp.float64(1.0) / raw_len
        dm0_transport = inv_len * (dm0_transport_raw - m0_transport * wp.dot(m0_transport, dm0_transport_raw))
    sin_theta = wp.dot(t1, wp.cross(m0_transport, m1))
    cos_theta = wp.dot(m0_transport, m1)
    dsin = wp.dot(dt1, wp.cross(m0_transport, m1)) + wp.dot(t1, wp.cross(dm0_transport, m1) + wp.cross(m0_transport, dm1))
    dcos = wp.dot(dm0_transport, m1) + wp.dot(m0_transport, dm1)
    denom_angle = wp.max(wp.float64(1e-12), sin_theta * sin_theta + cos_theta * cos_theta)
    return (cos_theta * dsin - sin_theta * dcos) / denom_angle

@wp.func
def _finite_curvature_binormal_jacobian_fp64(t0: wp.vec3d, t1: wp.vec3d, is_parent: bool) -> wp.mat33d:
    """Jacobian of the finite curvature binormal for one endpoint rotation.

    This is the matrix form of ``_finite_curvature_binormal_derivative`` and
    evaluates geometry shared by the three world-axis columns only once.
    """
    zero = wp.mat33d(wp.float64(0.0))
    raw_tangent_dot = wp.dot(t0, t1)
    tangent_dot = wp.clamp(raw_tangent_dot, -wp.float64(1.0), wp.float64(1.0))
    tangent_cross = wp.cross(t0, t1)
    denom = wp.float64(1.0) + tangent_dot
    cross_sq = wp.dot(tangent_cross, tangent_cross)
    if denom <= wp.float64(1e-12) and cross_sq <= wp.float64(1e-12):
        return zero
    identity = wp.identity(3, wp.float64)
    if is_parent:
        ddenom_domega = tangent_cross
        dcross_domega = wp.outer(t0, t1) - raw_tangent_dot * identity
    else:
        ddenom_domega = -tangent_cross
        dcross_domega = raw_tangent_dot * identity - wp.outer(t1, t0)
    denom_safe = wp.max(wp.float64(1e-12), denom)
    inv_denom = wp.float64(1.0) / denom_safe
    kb_raw = wp.float64(2.0) * inv_denom * tangent_cross
    dkb_domega = wp.float64(2.0) * inv_denom * dcross_domega
    if denom > wp.float64(1e-12):
        dkb_domega = dkb_domega - wp.float64(2.0) * inv_denom * inv_denom * wp.outer(tangent_cross, ddenom_domega)
    kb_len = wp.length(kb_raw)
    if kb_len > wp.float64(20.0):
        inv_len = wp.float64(1.0) / kb_len
        projection = wp.identity(3, wp.float64) - inv_len * inv_len * wp.outer(kb_raw, kb_raw)
        dkb_domega = wp.float64(20.0) * inv_len * projection * dkb_domega
    return dkb_domega

@wp.func
def _transported_twist_angle_jacobian_from_measure_fp64(measure: RodBendTwistMeasure_fp64, is_parent: bool) -> wp.vec3d:
    """Jacobian row of transported twist for one endpoint rotation.

    Use the tangent-bisector closed form for well-conditioned tangents. Near a
    fold, evaluate the full directional derivative along each world axis so the
    Jacobian remains consistent with the float32 transport residual.
    """
    t0 = measure.t0
    t1 = measure.t1
    denom = wp.float64(1.0) + wp.clamp(wp.dot(t0, t1), -wp.float64(1.0), wp.float64(1.0))
    if denom <= wp.float64(0.02):
        e0 = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
        e1 = wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.0))
        e2 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))
        return wp.vec3d(_transported_twist_angle_derivative_from_measure_fp64(measure, e0, is_parent), _transported_twist_angle_derivative_from_measure_fp64(measure, e1, is_parent), _transported_twist_angle_derivative_from_measure_fp64(measure, e2, is_parent))
    jacobian = (t0 + t1) / denom
    return -jacobian if is_parent else jacobian

@wp.func
def _rod_bend_twist_jacobian_z_from_measure_fp64(measure: RodBendTwistMeasure_fp64, is_parent: bool) -> wp.mat33d:
    """Jacobian of [bend_x, bend_y, twist_z] for rod joints with fixed local +Z.

    The local residual is exactly ``[bend_x, bend_y, twist_z]``, so no bend
    projector or twist-axis vector is needed in this hot path.
    """
    dkb_domega = _finite_curvature_binormal_jacobian_fp64(measure.t0, measure.t1, is_parent)
    if is_parent:
        dkb_domega = dkb_domega + wp.skew(measure.kb_world)
    parent_x_world = measure.m0
    parent_y_world = wp.cross(measure.t0, measure.m0)
    bend_jacobian_x = wp.transpose(dkb_domega) * parent_x_world
    bend_jacobian_y = wp.transpose(dkb_domega) * parent_y_world
    twist_jacobian = _transported_twist_angle_jacobian_from_measure_fp64(measure, is_parent)
    return wp.matrix_from_rows(bend_jacobian_x, bend_jacobian_y, twist_jacobian)

@wp.func
def _wrap_principal_angle_fp64(angle: wp.float64) -> wp.float64:
    """Wrap a bounded angular difference into ``[-pi, pi]``.

    Args:
        angle: Difference of two principal angles. The caller guarantees a
            value in ``[-2*pi, 2*pi]``.

    Returns:
        Equivalent principal angular difference.
    """
    if angle > wp.float64(3.141592653589793):
        angle -= wp.float64(2.0) * wp.float64(3.141592653589793)
    elif angle < -wp.float64(3.141592653589793):
        angle += wp.float64(2.0) * wp.float64(3.141592653589793)
    return angle

@wp.func
def _assemble_geometric_rod_kappa_z_fp64(q_wp: wp.quatd, kb_now_world: wp.vec3d, twist_now: wp.float64, kb_rest_local: wp.vec3d, twist_rest: wp.float64) -> wp.vec3d:
    """Assemble [bend_x, bend_y, twist_z] for SolverVBD local +Z rod joints."""
    bend_now_local = wp.quat_rotate(wp.quat_inverse(q_wp), kb_now_world)
    bend_residual_local = bend_now_local - kb_rest_local
    twist_residual = _wrap_principal_angle_fp64(twist_now - twist_rest)
    return wp.vec3d(bend_residual_local[0], bend_residual_local[1], twist_residual)

@wp.func
def _rod_bend_twist_delta_fp64(kappa: wp.vec3d, kappa_prev: wp.vec3d) -> wp.vec3d:
    """Return a temporal rod bend/twist strain increment.

    Args:
        kappa: Current ``[bend_x, bend_y, twist_z]`` strain.
        kappa_prev: Previous strain in the same representation.

    Returns:
        Bend increments from ordinary subtraction and the shortest signed
        principal-angle increment for twist.
    """
    return wp.vec3d(kappa[0] - kappa_prev[0], kappa[1] - kappa_prev[1], _wrap_principal_angle_fp64(kappa[2] - kappa_prev[2]))

@wp.func
def _diag_mul_mat33_fp64(d: wp.vec3d, m: wp.mat33d) -> wp.mat33d:
    """Return diag(d) * m without building a dense diagonal matrix."""
    return wp.matrix_from_rows(d[0] * wp.vec3d(m[0, 0], m[0, 1], m[0, 2]), d[1] * wp.vec3d(m[1, 0], m[1, 1], m[1, 2]), d[2] * wp.vec3d(m[2, 0], m[2, 1], m[2, 2]))

@wp.func
def _load_solve_weight_fp64(legacy_penalty_k: wp.array[wp.float64], compliant_rho: wp.array[wp.float64], idx: int, use_compliant_alm: int):
    """Load the active solve weight without reading the inactive array.

    Compliant ALM uses ``rho``, constant across the sweeps; legacy AVBD uses the
    mutable ``legacy_penalty_k`` (material stiffness in soft mode, a ramping
    penalty in hard mode).
    """
    if use_compliant_alm == 1:
        return compliant_rho[idx]
    return legacy_penalty_k[idx]

@wp.func
def _structural_row_has_stiffness_fp64(solve_weight: wp.float64, material_k: wp.float64, use_compliant_alm: int):
    """Return whether a structural row has stiffness in the selected formulation."""
    if use_compliant_alm == 1:
        return material_k > wp.float64(0.0)
    return solve_weight > wp.float64(0.0)

@wp.func
def evaluate_rod_bend_twist_force_hessian_z_fp64(q_wp: wp.quatd, q_wc: wp.quatd, kb_rest_local: wp.vec3d, twist_rest: wp.float64, q_wp_prev: wp.quatd, q_wc_prev: wp.quatd, is_parent: bool, K_elastic_diag: wp.vec3d, C0_force: wp.vec3d, sigma0: wp.vec3d, H_fric_diag: wp.vec3d, lambda_projected: wp.vec3d, K_damp_diag: wp.vec3d, damping_active: bool, dt: wp.float64):
    """Bend/twist torque and Hessian for SolverVBD local +Z rod joints.

    In the fixed rod material basis, local angular operators are diagonal:
    ``[bend_x, bend_y, twist_z]``. Keep them as vec3 row scales in the hot path
    instead of building dense local matrices.
    """
    inv_dt = wp.float64(1.0) / dt
    measure = _measure_rod_bend_twist_z_fp64(q_wp, q_wc)
    kappa_now_vec = _assemble_geometric_rod_kappa_z_fp64(q_wp, measure.kb_world, measure.twist, kb_rest_local, twist_rest)
    f_local = wp.cw_mul(K_elastic_diag, kappa_now_vec) - C0_force + sigma0 + lambda_projected
    H_local_diag = K_elastic_diag + H_fric_diag
    if damping_active:
        prev_measure = _measure_rod_bend_twist_z_fp64(q_wp_prev, q_wc_prev)
        kappa_prev_vec = _assemble_geometric_rod_kappa_z_fp64(q_wp_prev, prev_measure.kb_world, prev_measure.twist, kb_rest_local, twist_rest)
        dkappa_dt = _rod_bend_twist_delta_fp64(kappa_now_vec, kappa_prev_vec) * inv_dt
        f_local = f_local + wp.cw_mul(K_damp_diag, dkappa_dt)
        H_local_diag = H_local_diag + inv_dt * K_damp_diag
    J_body = _rod_bend_twist_jacobian_z_from_measure_fp64(measure, is_parent)
    H_aa = wp.transpose(J_body) * _diag_mul_mat33_fp64(H_local_diag, J_body)
    tau_world = -(wp.transpose(J_body) * f_local)
    return (tau_world, H_aa, kappa_now_vec, J_body)

@wp.func
def evaluate_rod_stretch_shear_force_hessian_fp64(X_wp: wp.transformd, X_wc: wp.transformd, X_wp_prev: wp.transformd, X_wc_prev: wp.transformd, parent_pose: wp.transformd, child_pose: wp.transformd, parent_com: wp.vec3d, child_com: wp.vec3d, is_parent: bool, k_diag: wp.vec3d, C0_force_local: wp.vec3d, lambda_local: wp.vec3d, kd_diag: wp.vec3d, damping_active: bool, dt: wp.float64):
    """Rod-joint stretch/shear anchor force, torque, and PSD Gauss-Newton self-Hessian.

    All inputs are parent-material: residual ``u = R_p^T (x_c - x_p) =
    [shear_x, shear_y, stretch_z]``, diagonal ``k_diag = (k_shear, k_shear,
    k_stretch)`` / ``kd_diag``, and local ``C0_force_local`` / ``lambda_local``.
    Elastic and AL are energy gradients, damping is dissipative in ``u``, and both
    bodies react at the shared child anchor, so the net internal wrench is zero.
    """
    x_p = wp.transform_get_translation(X_wp)
    x_c = wp.transform_get_translation(X_wc)
    q_wp = wp.transform_get_rotation(X_wp)
    if is_parent:
        com_w = wp.transform_point(parent_pose, parent_com)
    else:
        com_w = wp.transform_point(child_pose, child_com)
    r = x_c - com_w
    C_vec = x_c - x_p
    u = wp.quat_rotate_inv(q_wp, C_vec)
    psi = wp.cw_mul(k_diag, u) - C0_force_local + lambda_local
    k_s = k_diag[0]
    k_z = k_diag[2]
    h_s = k_s
    h_z = k_z
    if damping_active:
        inv_dt = wp.float64(1.0) / dt
        x_p_prev = wp.transform_get_translation(X_wp_prev)
        x_c_prev = wp.transform_get_translation(X_wc_prev)
        u_prev = wp.quat_rotate_inv(wp.transform_get_rotation(X_wp_prev), x_c_prev - x_p_prev)
        psi = psi + wp.cw_mul(kd_diag, (u - u_prev) * inv_dt)
        h_s = h_s + kd_diag[0] * inv_dt
        h_z = h_z + kd_diag[2] * inv_dt
    f_world = wp.quat_rotate(q_wp, psi)
    force = f_world if is_parent else -f_world
    t = _quat_rotate_local_z_fp64(q_wp)
    identity = wp.identity(3, wp.float64)
    K_eff = h_s * identity + (h_z - h_s) * wp.outer(t, t)
    H_ll = K_eff
    if is_parent:
        k_iso = wp.min(k_s, k_z)
        K_material = K_eff - k_iso * identity
        r_elastic = x_p - com_w
        rx_material = wp.skew(r)
        H_al = k_iso * wp.skew(r_elastic) + rx_material * K_material
        H_aa = k_iso * (wp.length_sq(r_elastic) * identity - wp.outer(r_elastic, r_elastic))
        H_aa = H_aa + wp.transpose(rx_material) * K_material * rx_material
    else:
        rx = wp.skew(r)
        H_al = rx * K_eff
        H_aa = wp.transpose(rx) * K_eff * rx
    torque = wp.cross(r, force)
    return (force, torque, H_ll, H_al, H_aa)

@wp.func
def _zero_force_hessian_fp64():
    """Zero (force, torque, H_ll, H_al, H_aa) tuple for early-exit paths."""
    return (wp.vec3d(wp.float64(0.0)), wp.vec3d(wp.float64(0.0)), wp.mat33d(wp.float64(0.0)), wp.mat33d(wp.float64(0.0)), wp.mat33d(wp.float64(0.0)))

@wp.func
def evaluate_joint_force_hessian_fp64(body_index: int, joint_index: int, body_q: wp.array[wp.transformd], body_q_prev: wp.array[wp.transformd], body_q_rest: wp.array[wp.transformd], body_com: wp.array[wp.vec3d], joint_type: wp.array[int], joint_enabled: wp.array[bool], joint_parent: wp.array[int], joint_child: wp.array[int], joint_X_p: wp.array[wp.transformd], joint_X_c: wp.array[wp.transformd], joint_axis: wp.array[wp.vec3d], joint_rod_rest_kb_local: wp.array[wp.vec3d], joint_rod_rest_twist: wp.array[wp.float64], joint_qd_start: wp.array[int], joint_target_q_start: wp.array[int], joint_constraint_start: wp.array[int], joint_penalty_k: wp.array[wp.float64], joint_rho: wp.array[wp.float64], joint_material_k: wp.array[wp.float64], joint_penalty_kd: wp.array[wp.float64], joint_sigma_start: wp.array[wp.vec3d], joint_C_fric: wp.array[wp.vec3d], joint_target_ke: wp.array[wp.float64], joint_target_kd: wp.array[wp.float64], joint_target_q: wp.array[wp.float64], joint_target_qd: wp.array[wp.float64], joint_limit_lower: wp.array[wp.float64], joint_limit_upper: wp.array[wp.float64], joint_limit_ke: wp.array[wp.float64], joint_limit_kd: wp.array[wp.float64], joint_drive_limit_support: wp.array[wp.float64], joint_drive_lambda: wp.array[wp.float64], joint_limit_lambda: wp.array[wp.float64], joint_lambda_lin: wp.array[wp.vec3d], joint_lambda_ang: wp.array[wp.vec3d], joint_C0_lin: wp.array[wp.vec3d], joint_C0_ang: wp.array[wp.vec3d], joint_is_hard: wp.array[wp.int32], stab_alpha: wp.float64, joint_compliant_alm: int, joint_dof_dim: wp.array2d[int], joint_rest_angle: wp.array[wp.float64], dt: wp.float64):
    """Compute VBD joint force and Hessian contributions for one body.

    Supported joint types: ROD, BALL, FIXED, REVOLUTE, PRISMATIC, D6.
    Rod joints use split stretch/shear and bend/twist helpers; other joints use
    projector-based linear/angular evaluators.

    Indexing:
        joint_constraint_start[j] is a solver-owned start offset into the per-constraint
        arrays (joint_penalty_k, joint_penalty_kd, joint_material_k, joint_rho,
        and joint_is_hard). Layout per joint type:
          - ROD:   4 scalars -> [stretch, shear, bend, twist]
          - BALL:  1 scalar  -> [linear]
          - FIXED: 2 scalars -> [linear, angular]
          - REVOLUTE:  3 scalars -> [linear, angular, ang_drive_limit]
          - PRISMATIC: 3 scalars -> [linear, angular, lin_drive_limit]
          - D6: 2 + lin_count + ang_count scalars -> [linear, angular, per-DOF drive/limit]
        Legacy drive/limit slots use AVBD-ramped penalty stiffness. Under
        compliant ALM, each free DOF is a scalar finite-material row with its
        own multiplier; active limits project onto the appropriate half-line.
    """
    jt = joint_type[joint_index]
    if jt != JointType.ROD and jt != JointType.BALL and (jt != JointType.FIXED) and (jt != JointType.REVOLUTE) and (jt != JointType.PRISMATIC) and (jt != JointType.D6):
        return _zero_force_hessian_fp64()
    if not joint_enabled[joint_index]:
        return _zero_force_hessian_fp64()
    parent_index = joint_parent[joint_index]
    child_index = joint_child[joint_index]
    if body_index != child_index and (parent_index < 0 or body_index != parent_index):
        return _zero_force_hessian_fp64()
    is_parent_body = parent_index >= 0 and body_index == parent_index
    X_pj = joint_X_p[joint_index]
    X_cj = joint_X_c[joint_index]
    if parent_index >= 0:
        parent_pose = body_q[parent_index]
        parent_pose_prev = body_q_prev[parent_index]
        parent_com = body_com[parent_index]
    else:
        parent_pose = wp.transformd(wp.vec3d(wp.float64(0.0)), wp.quat_identity(dtype=wp.float64))
        parent_pose_prev = parent_pose
        parent_com = wp.vec3d(wp.float64(0.0))
    child_pose = body_q[child_index]
    child_pose_prev = body_q_prev[child_index]
    child_com = body_com[child_index]
    X_wp = parent_pose * X_pj
    X_wc = child_pose * X_cj
    X_wp_prev = parent_pose_prev * X_pj
    X_wc_prev = child_pose_prev * X_cj
    c_start = joint_constraint_start[joint_index]
    q_wp = wp.transform_get_rotation(X_wp)
    q_wc = wp.transform_get_rotation(X_wc)
    q_wp_prev = wp.transform_get_rotation(X_wp_prev)
    q_wc_prev = wp.transform_get_rotation(X_wc_prev)
    if jt == JointType.ROD:
        stretch_idx = c_start
        shear_idx = c_start + 1
        bend_idx = c_start + 2
        twist_idx = c_start + 3
        solve_weight_stretch = _load_solve_weight_fp64(joint_penalty_k, joint_rho, stretch_idx, joint_compliant_alm)
        solve_weight_shear = _load_solve_weight_fp64(joint_penalty_k, joint_rho, shear_idx, joint_compliant_alm)
        solve_weight_bend = _load_solve_weight_fp64(joint_penalty_k, joint_rho, bend_idx, joint_compliant_alm)
        solve_weight_twist = _load_solve_weight_fp64(joint_penalty_k, joint_rho, twist_idx, joint_compliant_alm)
        material_stretch = joint_material_k[stretch_idx]
        material_shear = joint_material_k[shear_idx]
        material_bend = joint_material_k[bend_idx]
        material_twist = joint_material_k[twist_idx]
        kd_stretch = joint_penalty_kd[stretch_idx]
        kd_shear = joint_penalty_kd[shear_idx]
        kd_bend = joint_penalty_kd[bend_idx]
        kd_twist = joint_penalty_kd[twist_idx]
        total_force = wp.vec3d(wp.float64(0.0))
        total_torque = wp.vec3d(wp.float64(0.0))
        total_H_ll = wp.mat33d(wp.float64(0.0))
        total_H_al = wp.mat33d(wp.float64(0.0))
        total_H_aa = wp.mat33d(wp.float64(0.0))
        bend_stiff = _structural_row_has_stiffness_fp64(solve_weight_bend, material_bend, joint_compliant_alm)
        twist_stiff = _structural_row_has_stiffness_fp64(solve_weight_twist, material_twist, joint_compliant_alm)
        bend_active = bend_stiff or kd_bend > wp.float64(0.0)
        twist_active = twist_stiff or kd_twist > wp.float64(0.0)
        if bend_active or twist_active:
            lambda_ang = joint_lambda_ang[joint_index]
            C0_ang = joint_C0_ang[joint_index]
            bend_hard = bend_stiff and joint_compliant_alm == 0 and (joint_is_hard[bend_idx] == 1)
            twist_hard = twist_stiff and joint_compliant_alm == 0 and (joint_is_hard[twist_idx] == 1)
            bend_dual = wp.vec3d(lambda_ang[0], lambda_ang[1], wp.float64(0.0))
            twist_dual = wp.vec3d(wp.float64(0.0), wp.float64(0.0), lambda_ang[2])
            bend_dual_active = joint_compliant_alm == 1 or bend_hard
            twist_dual_active = joint_compliant_alm == 1 or twist_hard
            if not bend_dual_active:
                bend_dual = wp.vec3d(wp.float64(0.0))
            if not twist_dual_active:
                twist_dual = wp.vec3d(wp.float64(0.0))
            bend_primal_k, bend_dual_eff = _material_force_terms_fp64(solve_weight_bend, material_bend, bend_dual, joint_compliant_alm)
            twist_primal_k, twist_dual_eff = _material_force_terms_fp64(solve_weight_twist, material_twist, twist_dual, joint_compliant_alm)
            K_elastic_diag = wp.vec3d(bend_primal_k, bend_primal_k, twist_primal_k)
            K_damp_diag = wp.vec3d(kd_bend, kd_bend, kd_twist)
            damping_active = kd_bend > wp.float64(0.0) or kd_twist > wp.float64(0.0)
            bend_alpha = wp.float64(wp.float64(0.0))
            twist_alpha = wp.float64(wp.float64(0.0))
            if joint_compliant_alm == 1 or bend_hard:
                bend_alpha = stab_alpha
            if joint_compliant_alm == 1 or twist_hard:
                twist_alpha = stab_alpha
            sigma = wp.vec3d(wp.float64(0.0))
            H_fric_diag = wp.vec3d(wp.float64(0.0))
            lambda_projected = bend_dual_eff + twist_dual_eff
            C0_force = bend_primal_k * bend_alpha * wp.vec3d(C0_ang[0], C0_ang[1], wp.float64(0.0))
            C0_force = C0_force + twist_primal_k * twist_alpha * wp.vec3d(wp.float64(0.0), wp.float64(0.0), C0_ang[2])
            dahl_sigma = joint_sigma_start[joint_index]
            dahl_fric = joint_C_fric[joint_index]
            if bend_stiff and (not bend_hard):
                sigma = sigma + wp.vec3d(dahl_sigma[0], dahl_sigma[1], wp.float64(0.0))
                H_fric_diag = H_fric_diag + wp.vec3d(dahl_fric[0], dahl_fric[1], wp.float64(0.0))
            if twist_stiff and (not twist_hard):
                sigma = sigma + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dahl_sigma[2])
                H_fric_diag = H_fric_diag + wp.vec3d(wp.float64(0.0), wp.float64(0.0), dahl_fric[2])
            rod_torque, rod_H_aa, _rod_kappa, _rod_J = evaluate_rod_bend_twist_force_hessian_z_fp64(q_wp, q_wc, joint_rod_rest_kb_local[joint_index], joint_rod_rest_twist[joint_index], q_wp_prev, q_wc_prev, is_parent_body, K_elastic_diag, C0_force, sigma, H_fric_diag, lambda_projected, K_damp_diag, damping_active, dt)
            total_torque = total_torque + rod_torque
            total_H_aa = total_H_aa + rod_H_aa
        stretch_stiff = _structural_row_has_stiffness_fp64(solve_weight_stretch, material_stretch, joint_compliant_alm)
        shear_stiff = _structural_row_has_stiffness_fp64(solve_weight_shear, material_shear, joint_compliant_alm)
        stretch_active = stretch_stiff or kd_stretch > wp.float64(0.0)
        shear_active = shear_stiff or kd_shear > wp.float64(0.0)
        if stretch_active or shear_active:
            lambda_lin = joint_lambda_lin[joint_index]
            C0_lin = joint_C0_lin[joint_index]
            stretch_hard = stretch_stiff and joint_compliant_alm == 0 and (joint_is_hard[stretch_idx] == 1)
            shear_hard = shear_stiff and joint_compliant_alm == 0 and (joint_is_hard[shear_idx] == 1)
            stretch_dual = wp.vec3d(wp.float64(0.0), wp.float64(0.0), lambda_lin[2])
            shear_dual = wp.vec3d(lambda_lin[0], lambda_lin[1], wp.float64(0.0))
            stretch_dual_active = joint_compliant_alm == 1 or stretch_hard
            shear_dual_active = joint_compliant_alm == 1 or shear_hard
            if not stretch_dual_active:
                stretch_dual = wp.vec3d(wp.float64(0.0))
            if not shear_dual_active:
                shear_dual = wp.vec3d(wp.float64(0.0))
            stretch_primal_k, stretch_dual_eff = _material_force_terms_fp64(solve_weight_stretch, material_stretch, stretch_dual, joint_compliant_alm)
            shear_primal_k, shear_dual_eff = _material_force_terms_fp64(solve_weight_shear, material_shear, shear_dual, joint_compliant_alm)
            k_diag = wp.vec3d(shear_primal_k, shear_primal_k, stretch_primal_k)
            kd_diag = wp.vec3d(kd_shear, kd_shear, kd_stretch)
            damping_active = kd_stretch > wp.float64(0.0) or kd_shear > wp.float64(0.0)
            stretch_alpha = wp.float64(wp.float64(0.0))
            shear_alpha = wp.float64(wp.float64(0.0))
            if joint_compliant_alm == 1 or stretch_hard:
                stretch_alpha = stab_alpha
            if joint_compliant_alm == 1 or shear_hard:
                shear_alpha = stab_alpha
            lambda_local = stretch_dual_eff + shear_dual_eff
            C0_force_local = shear_primal_k * shear_alpha * wp.vec3d(C0_lin[0], C0_lin[1], wp.float64(0.0))
            C0_force_local = C0_force_local + stretch_primal_k * stretch_alpha * wp.vec3d(wp.float64(0.0), wp.float64(0.0), C0_lin[2])
            f_l, t_l, Hll_l, Hal_l, Haa_l = evaluate_rod_stretch_shear_force_hessian_fp64(X_wp, X_wc, X_wp_prev, X_wc_prev, parent_pose, child_pose, parent_com, child_com, is_parent_body, k_diag, C0_force_local, lambda_local, kd_diag, damping_active, dt)
            total_force = total_force + f_l
            total_torque = total_torque + t_l
            total_H_ll = total_H_ll + Hll_l
            total_H_al = total_H_al + Hal_l
            total_H_aa = total_H_aa + Haa_l
        return (total_force, total_torque, total_H_ll, total_H_al, total_H_aa)
    return _zero_force_hessian_fp64()
