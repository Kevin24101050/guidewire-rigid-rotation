# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Derived from Newton 1.6.1 rigid_vbd_kernels, with the jaw extension below.
# Floating point types are explicit double. Opt-in soft-normal/static-tangent
# jaw contacts reuse the native bounded Coulomb force/Hessian branch.
import warp as wp
from typing import Any
from .static_jaw_friction import selected_jaw, shared_contact_patch
from newton._src.solvers.vbd.rigid_vbd_kernels import *
from newton._src.solvers.vbd.rigid_vbd_kernels import _NUM_CONTACT_THREADS_PER_BODY,_SMALL_LENGTH_EPS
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
def _project_coulomb_tangent_fp64(tangent: wp.vec3d, tangent_length: wp.float64, cone_limit: wp.float64):
    """Project a tangent vector onto the Coulomb friction disk."""
    if cone_limit <= wp.float64(0.0):
        return wp.vec3d(wp.float64(0.0))
    if tangent_length > cone_limit:
        return tangent * (cone_limit / tangent_length)
    return tangent

@wp.func
def _regularized_coulomb_scale_fp64(u_norm: wp.float64, eps_u: wp.float64) -> wp.float64:
    """Return a linearly regularized reciprocal-slip factor.

    A positive ``eps_u`` continues ``1/u`` below the threshold with matching
    value and slope; otherwise the exact reciprocal is used for positive slip.
    """
    if u_norm > eps_u and u_norm > wp.float64(0.0):
        return wp.float64(1.0) / u_norm
    if eps_u > wp.float64(0.0):
        return (-u_norm / eps_u + wp.float64(2.0)) / eps_u
    return wp.float64(0.0)

@wp.func
def _contact_force_terms_fp64(normal_rho: wp.float64, material_k: wp.float64, lam: wp.vec3d, normal: wp.vec3d):
    """Apply the ALM scaling to a contact multiplier's normal component only.

    Returns the ``(k, lam_eff)`` pair of the force ``k*C + lam_eff``. Friction is
    a Coulomb bound with no material stiffness, so it passes through unscaled.
    """
    lambda_n = wp.dot(lam, normal)
    normal_primal_k, lambda_n_eff = _material_force_terms_fp64(normal_rho, material_k, lambda_n, 1)
    lam_n = normal * lambda_n
    return (normal_primal_k, normal * lambda_n_eff + (lam - lam_n))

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
def evaluate_rigid_contact_from_collision_fp64(body_a_index: int, body_b_index: int, body_q: wp.array[wp.transformd], body_q_prev: wp.array[wp.transformd], body_com: wp.array[wp.vec3d], contact_point_a_local: wp.vec3d, contact_point_b_local: wp.vec3d, contact_offset_a_local: wp.vec3d, contact_offset_b_local: wp.vec3d, contact_normal: wp.vec3d, penetration_depth: wp.float64, normal_solve_weight: wp.float64, contact_material_ke: wp.float64, contact_tangent_rho: wp.float64, contact_kd: wp.float64, contact_lam: wp.vec3d, friction_mu: wp.float64, friction_epsilon: wp.float64, legacy_hard_contact: int, contact_compliant_alm: int, dt: wp.float64, friction_c0: wp.vec3d, shared_patch: int):
    """Compute rigid-contact forces and 3x3 Hessian blocks for a contact pair.

    Legacy hard and compliant ALM contacts use displacement-based projected
    Coulomb friction; legacy soft contact uses velocity-based IPC friction.

    Returns:
        10-tuple: (force_a, torque_a, H_ll_a, H_al_a, H_aa_a,
                   force_b, torque_b, H_ll_b, H_al_b, H_aa_b)
    """
    normal_primal_k = normal_solve_weight
    contact_lam_eff = contact_lam
    if contact_compliant_alm == 1:
        normal_primal_k, contact_lam_eff = _contact_force_terms_fp64(normal_solve_weight, contact_material_ke, contact_lam, contact_normal)
    lam_n = wp.dot(contact_lam_eff, contact_normal)
    if penetration_depth <= wp.float64(1e-09) and lam_n <= wp.float64(0.0):
        zero_vec = wp.vec3d(wp.float64(0.0))
        zero_mat = wp.mat33d(wp.float64(0.0))
        return (zero_vec, zero_vec, zero_mat, zero_mat, zero_mat, zero_vec, zero_vec, zero_mat, zero_mat, zero_mat)
    f_n = normal_primal_k * penetration_depth + lam_n
    if normal_primal_k <= wp.float64(0.0):
        zero_vec = wp.vec3d(wp.float64(0.0))
        zero_mat = wp.mat33d(wp.float64(0.0))
        return (zero_vec, zero_vec, zero_mat, zero_mat, zero_mat, zero_vec, zero_vec, zero_mat, zero_mat, zero_mat)
    f_n = wp.max(f_n, wp.float64(0.0))
    if f_n == wp.float64(0.0) and (legacy_hard_contact == 0 or contact_compliant_alm == 1):
        zero_vec = wp.vec3d(wp.float64(0.0))
        zero_mat = wp.mat33d(wp.float64(0.0))
        return (zero_vec, zero_vec, zero_mat, zero_mat, zero_mat, zero_vec, zero_vec, zero_mat, zero_mat, zero_mat)
    if body_a_index < 0:
        X_wa = wp.transform_identity(dtype=wp.float64)
        X_wa_prev = wp.transform_identity(dtype=wp.float64)
        body_a_com_local = wp.vec3d(wp.float64(0.0))
    else:
        X_wa = body_q[body_a_index]
        X_wa_prev = body_q_prev[body_a_index]
        body_a_com_local = body_com[body_a_index]
    if body_b_index < 0:
        X_wb = wp.transform_identity(dtype=wp.float64)
        X_wb_prev = wp.transform_identity(dtype=wp.float64)
        body_b_com_local = wp.vec3d(wp.float64(0.0))
    else:
        X_wb = body_q[body_b_index]
        X_wb_prev = body_q_prev[body_b_index]
        body_b_com_local = body_com[body_b_index]
    x_com_a_now = wp.transform_point(X_wa, body_a_com_local)
    x_com_b_now = wp.transform_point(X_wb, body_b_com_local)
    x_s_a_now = wp.transform_point(X_wa, contact_point_a_local)
    x_s_b_now = wp.transform_point(X_wb, contact_point_b_local)
    x_s_a_prev = wp.transform_point(X_wa_prev, contact_point_a_local)
    x_s_b_prev = wp.transform_point(X_wb_prev, contact_point_b_local)
    x_c_a_now = contact_surface_point_fp64(X_wa, contact_point_a_local, contact_offset_a_local)
    x_c_b_now = contact_surface_point_fp64(X_wb, contact_point_b_local, contact_offset_b_local)
    x_c_a_prev = contact_surface_point_fp64(X_wa_prev, contact_point_a_local, contact_offset_a_local)
    x_c_b_prev = contact_surface_point_fp64(X_wb_prev, contact_point_b_local, contact_offset_b_local)
    if shared_patch == 1:
        patch, old_a, old_b=shared_contact_patch(X_wa,X_wb,X_wa_prev,X_wb_prev,contact_point_a_local+contact_offset_a_local,contact_point_b_local+contact_offset_b_local)
        x_c_a_now=patch;x_c_b_now=patch;x_c_a_prev=old_a;x_c_b_prev=old_b
    n_outer = wp.outer(contact_normal, contact_normal)
    I3 = wp.identity(n=3, dtype=wp.float64)
    v_rel_n = (x_s_b_now - x_s_b_prev - x_s_a_now + x_s_a_prev) / dt
    v_dot_n = wp.dot(contact_normal, v_rel_n)
    v_rel_t = (x_c_b_now - x_c_b_prev - x_c_a_now + x_c_a_prev) / dt
    v_t = v_rel_t - contact_normal * wp.dot(contact_normal, v_rel_t)
    f_n_vec = contact_normal * f_n
    K_n = normal_primal_k * n_outer
    f_t_vec = wp.vec3d(wp.float64(0.0))
    K_t = wp.mat33d(wp.float64(0.0))
    if legacy_hard_contact == 1 or contact_compliant_alm == 1:
        if friction_mu > wp.float64(0.0) and f_n > wp.float64(0.0):
            rho_t = normal_solve_weight
            if contact_compliant_alm == 1:
                rho_t = contact_tangent_rho
            tangential_disp = -(v_t * dt)
            lam_t = contact_lam_eff - contact_normal * lam_n
            f_t_vec = rho_t * (tangential_disp + friction_c0) + lam_t
            f_t_len = wp.length(f_t_vec)
            cone_limit = friction_mu * f_n
            if contact_compliant_alm == 1 and f_t_len > cone_limit:
                t_hat = f_t_vec / f_t_len
                t_outer = wp.outer(t_hat, t_hat)
                slip_norm = wp.length(tangential_disp)
                sliding_solve_metric = cone_limit * _regularized_coulomb_scale_fp64(slip_norm, friction_epsilon * dt)
                K_t = cone_limit / f_t_len * rho_t * (I3 - n_outer - t_outer)
                K_t = K_t + sliding_solve_metric * t_outer
            else:
                K_t = rho_t * (I3 - n_outer)
            f_t_vec = _project_coulomb_tangent_fp64(f_t_vec, f_t_len, cone_limit)
    elif friction_mu > wp.float64(0.0) and f_n > wp.float64(0.0):
        f_friction, K_friction = compute_projected_isotropic_friction_fp64(friction_mu, f_n, contact_normal, v_t * dt, friction_epsilon * dt)
        f_t_vec = f_friction
        K_t = K_friction
    if contact_kd > wp.float64(0.0) and v_dot_n < wp.float64(0.0) and (f_n > wp.float64(0.0)):
        f_n_vec = f_n_vec - contact_kd * v_dot_n * contact_normal
        K_n = K_n + contact_kd / dt * n_outer
    f_total = f_n_vec + f_t_vec
    K_total = K_n + K_t
    r_s_a = x_s_a_now - x_com_a_now
    r_c_a = x_c_a_now - x_com_a_now
    r_s_b = x_s_b_now - x_com_b_now
    r_c_b = x_c_b_now - x_com_b_now
    if shared_patch == 1:
        r_s_a=r_c_a;r_s_b=r_c_b
    r_s_a_skew_T = wp.transpose(wp.skew(r_s_a))
    r_c_a_skew_T = wp.transpose(wp.skew(r_c_a))
    h_al_a = -(r_s_a_skew_T * K_n + r_c_a_skew_T * K_t)
    h_aa_a = r_s_a_skew_T * K_n * wp.skew(r_s_a) + r_c_a_skew_T * K_t * wp.skew(r_c_a)
    r_s_b_skew_T = wp.transpose(wp.skew(r_s_b))
    r_c_b_skew_T = wp.transpose(wp.skew(r_c_b))
    h_al_b = -(r_s_b_skew_T * K_n + r_c_b_skew_T * K_t)
    h_aa_b = r_s_b_skew_T * K_n * wp.skew(r_s_b) + r_c_b_skew_T * K_t * wp.skew(r_c_b)
    torque_a = wp.cross(r_s_a, -f_n_vec) + wp.cross(r_c_a, -f_t_vec)
    torque_b = wp.cross(r_s_b, f_n_vec) + wp.cross(r_c_b, f_t_vec)
    return (-f_total, torque_a, K_total, h_al_a, h_aa_a, f_total, torque_b, K_total, h_al_b, h_aa_b)

@wp.func
def compute_projected_isotropic_friction_fp64(friction_mu: wp.float64, normal_load: wp.float64, n_hat: wp.vec3d, slip_u: wp.vec3d, eps_u: wp.float64) -> tuple[wp.vec3d, wp.mat33d]:
    """Isotropic Coulomb friction in world frame using projector P = I - n n^T.

    Regularization: if ||u_t|| <= eps_u, uses a linear ramp; otherwise 1/||u_t||.

    Args:
        friction_mu: Coulomb friction coefficient (>= 0).
        normal_load: Normal load magnitude (>= 0).
        n_hat: Unit contact normal (world frame).
        slip_u: Tangential slip displacement over dt (world frame).
        eps_u: Smoothing distance (same units as slip_u, > 0).

    Returns:
        tuple[wp.vec3, wp.mat33]: (force, Hessian) in world frame.
    """
    dot_nu = wp.dot(n_hat, slip_u)
    u_t = slip_u - n_hat * dot_nu
    u_norm = wp.length(u_t)
    if u_norm > wp.float64(0.0):
        scale = friction_mu * normal_load * _regularized_coulomb_scale_fp64(u_norm, eps_u)
        f = -(scale * u_t)
        K = scale * (wp.identity(3, wp.float64) - wp.outer(n_hat, n_hat))
    else:
        f = wp.vec3d(wp.float64(0.0))
        K = wp.mat33d(wp.float64(0.0))
    return (f, K)

@wp.kernel
def accumulate_body_body_contacts_per_body_fp64(dt: wp.float64, color_group: wp.array[wp.int32], body_q_prev: wp.array[wp.transformd], body_q: wp.array[wp.transformd], body_com: wp.array[wp.vec3d], body_inv_mass: wp.array[wp.float64], friction_epsilon: wp.float64, contact_penalty_k: wp.array[wp.float64], contact_normal_rho: wp.array[wp.float64], contact_material_ke: wp.array[wp.float64], contact_material_kd: wp.array[wp.float64], contact_material_mu: wp.array[wp.float64], contact_tangent_rho: wp.array[wp.float64], contact_lambda: wp.array[wp.vec3d], contact_C0: wp.array[wp.vec3d], stab_alpha: wp.float64, legacy_hard_contacts: int, contact_compliant_alm: int, rigid_contact_count: wp.array[int], rigid_contact_shape0: wp.array[int], rigid_contact_shape1: wp.array[int], rigid_contact_point0: wp.array[wp.vec3d], rigid_contact_point1: wp.array[wp.vec3d], rigid_contact_offset0: wp.array[wp.vec3d], rigid_contact_offset1: wp.array[wp.vec3d], rigid_contact_normal: wp.array[wp.vec3d], rigid_contact_margin0: wp.array[wp.float64], rigid_contact_margin1: wp.array[wp.float64], shape_body: wp.array[wp.int32], body_contact_buffer_pre_alloc: int, body_contact_counts: wp.array[wp.int32], body_contact_indices: wp.array[wp.int32], static_friction_shapes: wp.array[int], body_forces: wp.array[wp.vec3d], body_torques: wp.array[wp.vec3d], body_hessian_ll: wp.array[wp.mat33d], body_hessian_al: wp.array[wp.mat33d], body_hessian_aa: wp.array[wp.mat33d]):
    """
    Per-body contact force/Hessian accumulation (compliant ALM or legacy penalty)
    with _NUM_CONTACT_THREADS_PER_BODY strided threads.
    """
    tid = wp.tid()
    body_idx_in_group = tid // _NUM_CONTACT_THREADS_PER_BODY
    thread_id_within_body = tid % _NUM_CONTACT_THREADS_PER_BODY
    if body_idx_in_group >= color_group.shape[0]:
        return
    body_id = color_group[body_idx_in_group]
    if body_inv_mass[body_id] <= wp.float64(0.0):
        return
    num_contacts = body_contact_counts[body_id]
    if num_contacts > body_contact_buffer_pre_alloc:
        num_contacts = body_contact_buffer_pre_alloc
    if thread_id_within_body >= num_contacts:
        return
    contact_count = rigid_contact_count[0]
    force_acc = wp.vec3d(wp.float64(0.0))
    torque_acc = wp.vec3d(wp.float64(0.0))
    h_ll_acc = wp.mat33d(wp.float64(0.0))
    h_al_acc = wp.mat33d(wp.float64(0.0))
    h_aa_acc = wp.mat33d(wp.float64(0.0))
    i = thread_id_within_body
    while i < num_contacts:
        contact_idx = body_contact_indices[body_id * body_contact_buffer_pre_alloc + i]
        if contact_idx >= contact_count:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue
        s0 = rigid_contact_shape0[contact_idx]
        s1 = rigid_contact_shape1[contact_idx]
        b0 = shape_body[s0] if s0 >= 0 else -1
        b1 = shape_body[s1] if s1 >= 0 else -1
        if b0 != body_id and b1 != body_id:
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue
        cp0_local = rigid_contact_point0[contact_idx]
        cp1_local = rigid_contact_point1[contact_idx]
        cp0_offset_local = rigid_contact_offset0[contact_idx]
        cp1_offset_local = rigid_contact_offset1[contact_idx]
        contact_normal = rigid_contact_normal[contact_idx]
        cp0_world = wp.transform_point(body_q[b0], cp0_local) if b0 >= 0 else cp0_local
        cp1_world = wp.transform_point(body_q[b1], cp1_local) if b1 >= 0 else cp1_local
        C_n = -contact_surface_separation_fp64(cp0_world, cp1_world, contact_normal, rigid_contact_margin0[contact_idx], rigid_contact_margin1[contact_idx])
        lam_n = wp.float64(wp.float64(0.0))
        C_eff = C_n
        lam_vec = wp.vec3d(wp.float64(0.0))
        normal_solve_weight = _load_solve_weight_fp64(contact_penalty_k, contact_normal_rho, contact_idx, contact_compliant_alm)
        material_k = contact_material_ke[contact_idx]
        friction_c0 = wp.vec3d(wp.float64(0.0))
        if legacy_hard_contacts == 1 or contact_compliant_alm == 1:
            lam_vec = contact_lambda[contact_idx]
            lam_n = wp.dot(lam_vec, contact_normal)
            C0_vec = contact_C0[contact_idx]
            C0_n = wp.dot(contact_normal, C0_vec)
            C_eff = C_n - stab_alpha * C0_n
            friction_c0 = (wp.float64(1.0) - stab_alpha) * (C0_vec - contact_normal * C0_n)
        elif selected_jaw(static_friction_shapes,s0,s1):
            lam_vec=contact_lambda[contact_idx]
            lam_vec=lam_vec-contact_normal*wp.dot(lam_vec,contact_normal)
        if C_n <= wp.float64(1e-09) and lam_n <= wp.float64(0.0):
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue
        normal_primal_k, lambda_n_eff = _material_force_terms_fp64(normal_solve_weight, material_k, lam_n, contact_compliant_alm)
        f_n_check = normal_primal_k * C_eff + lambda_n_eff
        if f_n_check <= wp.float64(0.0) and lam_n <= wp.float64(0.0):
            i += _NUM_CONTACT_THREADS_PER_BODY
            continue
        contact_kd = contact_material_kd[contact_idx]
        contact_mu = contact_material_mu[contact_idx]
        force_0, torque_0, h_ll_0, h_al_0, h_aa_0, force_1, torque_1, h_ll_1, h_al_1, h_aa_1 = evaluate_rigid_contact_from_collision_fp64(b0, b1, body_q, body_q_prev, body_com, cp0_local, cp1_local, cp0_offset_local, cp1_offset_local, contact_normal, C_eff, normal_solve_weight, material_k, contact_tangent_rho[contact_idx], contact_kd, lam_vec, contact_mu, friction_epsilon, wp.max(legacy_hard_contacts,int(selected_jaw(static_friction_shapes,s0,s1))), contact_compliant_alm, dt, friction_c0, int(selected_jaw(static_friction_shapes,s0,s1)))
        if body_id == b0:
            force_acc += force_0
            torque_acc += torque_0
            h_ll_acc += h_ll_0
            h_al_acc += h_al_0
            h_aa_acc += h_aa_0
        else:
            force_acc += force_1
            torque_acc += torque_1
            h_ll_acc += h_ll_1
            h_al_acc += h_al_1
            h_aa_acc += h_aa_1
        i += _NUM_CONTACT_THREADS_PER_BODY
    wp.atomic_add(body_forces, body_id, force_acc)
    wp.atomic_add(body_torques, body_id, torque_acc)
    wp.atomic_add(body_hessian_ll, body_id, h_ll_acc)
    wp.atomic_add(body_hessian_al, body_id, h_al_acc)
    wp.atomic_add(body_hessian_aa, body_id, h_aa_acc)

@wp.kernel
def compute_rigid_contact_forces_fp64(dt: wp.float64, rigid_contact_count: wp.array[int], rigid_contact_shape0: wp.array[int], rigid_contact_shape1: wp.array[int], rigid_contact_point0: wp.array[wp.vec3d], rigid_contact_point1: wp.array[wp.vec3d], rigid_contact_offset0: wp.array[wp.vec3d], rigid_contact_offset1: wp.array[wp.vec3d], rigid_contact_normal: wp.array[wp.vec3d], rigid_contact_margin0: wp.array[wp.float64], rigid_contact_margin1: wp.array[wp.float64], shape_body: wp.array[wp.int32], body_q: wp.array[wp.transformd], body_q_prev: wp.array[wp.transformd], body_com: wp.array[wp.vec3d], contact_penalty_k: wp.array[wp.float64], contact_normal_rho: wp.array[wp.float64], contact_material_ke: wp.array[wp.float64], contact_material_kd: wp.array[wp.float64], contact_material_mu: wp.array[wp.float64], contact_tangent_rho: wp.array[wp.float64], contact_lambda: wp.array[wp.vec3d], contact_C0: wp.array[wp.vec3d], stab_alpha: wp.float64, legacy_hard_contacts: int, contact_compliant_alm: int, friction_epsilon: wp.float64, static_friction_shapes: wp.array[int], out_body0: wp.array[wp.int32], out_body1: wp.array[wp.int32], out_point0_world: wp.array[wp.vec3d], out_point1_world: wp.array[wp.vec3d], out_force_on_body1: wp.array[wp.vec3d]):
    """Compute per-contact forces in world space."""
    contact_idx = wp.tid()
    rc = rigid_contact_count[0]
    if contact_idx >= rc:
        out_body0[contact_idx] = wp.int32(-1)
        out_body1[contact_idx] = wp.int32(-1)
        out_point0_world[contact_idx] = wp.vec3d(wp.float64(0.0))
        out_point1_world[contact_idx] = wp.vec3d(wp.float64(0.0))
        out_force_on_body1[contact_idx] = wp.vec3d(wp.float64(0.0))
        return
    s0 = rigid_contact_shape0[contact_idx]
    s1 = rigid_contact_shape1[contact_idx]
    if s0 < 0 or s1 < 0:
        out_body0[contact_idx] = wp.int32(-1)
        out_body1[contact_idx] = wp.int32(-1)
        out_point0_world[contact_idx] = wp.vec3d(wp.float64(0.0))
        out_point1_world[contact_idx] = wp.vec3d(wp.float64(0.0))
        out_force_on_body1[contact_idx] = wp.vec3d(wp.float64(0.0))
        return
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    out_body0[contact_idx] = b0
    out_body1[contact_idx] = b1
    cp0_local = rigid_contact_point0[contact_idx]
    cp1_local = rigid_contact_point1[contact_idx]
    cp0_offset_local = rigid_contact_offset0[contact_idx]
    cp1_offset_local = rigid_contact_offset1[contact_idx]
    contact_normal = rigid_contact_normal[contact_idx]
    cp0_world = wp.transform_point(body_q[b0], cp0_local) if b0 >= 0 else cp0_local
    cp1_world = wp.transform_point(body_q[b1], cp1_local) if b1 >= 0 else cp1_local
    out_point0_world[contact_idx] = wp.transform_point(body_q[b0], cp0_local + cp0_offset_local) if b0 >= 0 else cp0_local + cp0_offset_local
    out_point1_world[contact_idx] = wp.transform_point(body_q[b1], cp1_local + cp1_offset_local) if b1 >= 0 else cp1_local + cp1_offset_local
    if selected_jaw(static_friction_shapes,s0,s1):
        patch=(out_point0_world[contact_idx]+out_point1_world[contact_idx])*wp.float64(.5)
        out_point0_world[contact_idx]=patch;out_point1_world[contact_idx]=patch
    C_n = -contact_surface_separation_fp64(cp0_world, cp1_world, contact_normal, rigid_contact_margin0[contact_idx], rigid_contact_margin1[contact_idx])
    lam_n = wp.float64(wp.float64(0.0))
    C_eff = C_n
    lam_vec = wp.vec3d(wp.float64(0.0))
    normal_solve_weight = _load_solve_weight_fp64(contact_penalty_k, contact_normal_rho, contact_idx, contact_compliant_alm)
    material_k = contact_material_ke[contact_idx]
    friction_c0 = wp.vec3d(wp.float64(0.0))
    if legacy_hard_contacts == 1 or contact_compliant_alm == 1:
        lam_vec = contact_lambda[contact_idx]
        lam_n = wp.dot(lam_vec, contact_normal)
        C0_vec = contact_C0[contact_idx]
        C0_n = wp.dot(contact_normal, C0_vec)
        C_eff = C_n - stab_alpha * C0_n
        friction_c0 = (wp.float64(1.0) - stab_alpha) * (C0_vec - contact_normal * C0_n)
    elif selected_jaw(static_friction_shapes,s0,s1):
        lam_vec=contact_lambda[contact_idx]
        lam_vec=lam_vec-contact_normal*wp.dot(lam_vec,contact_normal)
    normal_primal_k, lambda_n_eff = _material_force_terms_fp64(normal_solve_weight, material_k, lam_n, contact_compliant_alm)
    f_n_check = normal_primal_k * C_eff + lambda_n_eff
    if (C_n <= wp.float64(1e-09) or f_n_check <= wp.float64(0.0)) and lam_n <= wp.float64(0.0):
        out_force_on_body1[contact_idx] = wp.vec3d(wp.float64(0.0))
        return
    contact_kd = contact_material_kd[contact_idx]
    contact_mu = contact_material_mu[contact_idx]
    _force_0, _torque_0, _h_ll_0, _h_al_0, _h_aa_0, force_1, _torque_1, _h_ll_1, _h_al_1, _h_aa_1 = evaluate_rigid_contact_from_collision_fp64(int(b0), int(b1), body_q, body_q_prev, body_com, cp0_local, cp1_local, cp0_offset_local, cp1_offset_local, contact_normal, C_eff, normal_solve_weight, material_k, contact_tangent_rho[contact_idx], contact_kd, lam_vec, contact_mu, friction_epsilon, wp.max(legacy_hard_contacts,int(selected_jaw(static_friction_shapes,s0,s1))), contact_compliant_alm, dt, friction_c0, int(selected_jaw(static_friction_shapes,s0,s1)))
    out_force_on_body1[contact_idx] = force_1

@wp.func
def contact_surface_separation_fp64(point0_world: wp.vec3d, point1_world: wp.vec3d, normal: wp.vec3d, margin0: wp.float64, margin1: wp.float64) -> wp.float64:
    """Signed separation between the two effective contact surfaces along the normal.

    Positive values are a gap; negative values are penetration.

    Args:
        point0_world: Support-shape contact point on shape 0 [m], world space.
        point1_world: Support-shape contact point on shape 1 [m], world space.
        normal: Unit contact normal pointing from shape 0 toward shape 1.
        margin0: Effective surface thickness of shape 0 [m] (effective radius + margin).
        margin1: Effective surface thickness of shape 1 [m].

    Returns:
        Separation between the effective surfaces [m].
    """
    return wp.dot(normal, point1_world - point0_world) - (margin0 + margin1)

@wp.func
def contact_surface_point_fp64(X_wb: wp.transformd, point_local: wp.vec3d, offset_local: wp.vec3d) -> wp.vec3d:
    """World-space effective-surface contact point for one shape.

    Shifts the body-frame support point by the body-frame surface offset and maps the result
    to world space. Because the offset is expressed in the body frame, a persisted/reused
    contact tracks the material point under rotation.

    Args:
        X_wb: Body-to-world transform of the shape's body.
        point_local: Support-shape contact point in the body frame [m].
        offset_local: Surface offset in the body frame [m] (effective thickness along the normal).

    Returns:
        Effective-surface contact point [m], world space.
    """
    return wp.transform_point(X_wb, point_local + offset_local)
