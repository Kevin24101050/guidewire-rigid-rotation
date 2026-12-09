import warp as wp
import numpy as np
from ._native_rod64 import evaluate_joint_force_hessian_fp64, _measure_rod_bend_twist_z_fp64, _rod_bend_twist_jacobian_z_from_measure_fp64
Mat6d=wp.types.matrix(shape=(6,6),dtype=wp.float64)
Vec6d=wp.types.vector(length=6,dtype=wp.float64)
@wp.kernel
def assemble_chain_pairs64(body_q: wp.array[wp.transformd], body_q_prev: wp.array[wp.transformd], body_q_rest: wp.array[wp.transformd], body_com: wp.array[wp.vec3d], joint_type: wp.array[int], joint_enabled: wp.array[bool], joint_parent: wp.array[int], joint_child: wp.array[int], joint_X_p: wp.array[wp.transformd], joint_X_c: wp.array[wp.transformd], joint_axis: wp.array[wp.vec3d], joint_rod_rest_kb_local: wp.array[wp.vec3d], joint_rod_rest_twist: wp.array[wp.float64], joint_qd_start: wp.array[int], joint_target_q_start: wp.array[int], joint_constraint_start: wp.array[int], joint_penalty_k: wp.array[wp.float64], joint_rho: wp.array[wp.float64], joint_material_k: wp.array[wp.float64], joint_penalty_kd: wp.array[wp.float64], joint_sigma_start: wp.array[wp.vec3d], joint_C_fric: wp.array[wp.vec3d], joint_target_ke: wp.array[wp.float64], joint_target_kd: wp.array[wp.float64], joint_target_q: wp.array[wp.float64], joint_target_qd: wp.array[wp.float64], joint_limit_lower: wp.array[wp.float64], joint_limit_upper: wp.array[wp.float64], joint_limit_ke: wp.array[wp.float64], joint_limit_kd: wp.array[wp.float64], joint_drive_limit_support: wp.array[wp.float64], joint_drive_lambda: wp.array[wp.float64], joint_limit_lambda: wp.array[wp.float64], joint_lambda_lin: wp.array[wp.vec3d], joint_lambda_ang: wp.array[wp.vec3d], joint_C0_lin: wp.array[wp.vec3d], joint_C0_ang: wp.array[wp.vec3d], joint_is_hard: wp.array[wp.int32], stab_alpha: wp.float64, joint_compliant_alm: int, joint_dof_dim: wp.array2d[int], joint_rest_angle: wp.array[wp.float64], dt: wp.float64, diag_parent: wp.array(dtype=Mat6d), diag_child: wp.array(dtype=Mat6d), cross_block: wp.array(dtype=Mat6d), force_parent: wp.array(dtype=Vec6d), force_child: wp.array(dtype=Vec6d)):
    j = wp.tid()
    p = joint_parent[j]
    c = joint_child[j]
    fp, tp, hllp, halp, haap = evaluate_joint_force_hessian_fp64(p, j, body_q, body_q_prev, body_q_rest, body_com, joint_type, joint_enabled, joint_parent, joint_child, joint_X_p, joint_X_c, joint_axis, joint_rod_rest_kb_local, joint_rod_rest_twist, joint_qd_start, joint_target_q_start, joint_constraint_start, joint_penalty_k, joint_rho, joint_material_k, joint_penalty_kd, joint_sigma_start, joint_C_fric, joint_target_ke, joint_target_kd, joint_target_q, joint_target_qd, joint_limit_lower, joint_limit_upper, joint_limit_ke, joint_limit_kd, joint_drive_limit_support, joint_drive_lambda, joint_limit_lambda, joint_lambda_lin, joint_lambda_ang, joint_C0_lin, joint_C0_ang, joint_is_hard, stab_alpha, joint_compliant_alm, joint_dof_dim, joint_rest_angle, dt)
    fc, tc, hllc, halc, haac = evaluate_joint_force_hessian_fp64(c, j, body_q, body_q_prev, body_q_rest, body_com, joint_type, joint_enabled, joint_parent, joint_child, joint_X_p, joint_X_c, joint_axis, joint_rod_rest_kb_local, joint_rod_rest_twist, joint_qd_start, joint_target_q_start, joint_constraint_start, joint_penalty_k, joint_rho, joint_material_k, joint_penalty_kd, joint_sigma_start, joint_C_fric, joint_target_ke, joint_target_kd, joint_target_q, joint_target_qd, joint_limit_lower, joint_limit_upper, joint_limit_ke, joint_limit_kd, joint_drive_limit_support, joint_drive_lambda, joint_limit_lambda, joint_lambda_lin, joint_lambda_ang, joint_C0_lin, joint_C0_ang, joint_is_hard, stab_alpha, joint_compliant_alm, joint_dof_dim, joint_rest_angle, dt)
    force_parent[j] = Vec6d(wp.float64(fp[0]), wp.float64(fp[1]), wp.float64(fp[2]), wp.float64(tp[0]), wp.float64(tp[1]), wp.float64(tp[2]))
    force_child[j] = Vec6d(wp.float64(fc[0]), wp.float64(fc[1]), wp.float64(fc[2]), wp.float64(tc[0]), wp.float64(tc[1]), wp.float64(tc[2]))
    P = body_q[p] * joint_X_p[j]
    C = body_q[c] * joint_X_c[j]
    xchild = wp.transform_get_translation(C)
    cp = wp.transform_point(body_q[p], body_com[p])
    cc = wp.transform_point(body_q[c], body_com[c])
    rotp = wp.transform_get_rotation(P)
    RT = wp.transpose(wp.mat33d(wp.quat_to_matrix(rotp)))
    linear_p = RT * wp.skew(wp.vec3d(xchild) - wp.vec3d(cp))
    linear_c = -RT * wp.skew(wp.vec3d(xchild) - wp.vec3d(cc))
    measure = _measure_rod_bend_twist_z_fp64(rotp, wp.transform_get_rotation(C))
    angular_p = wp.mat33d(_rod_bend_twist_jacobian_z_from_measure_fp64(measure, True))
    angular_c = wp.mat33d(_rod_bend_twist_jacobian_z_from_measure_fp64(measure, False))
    Jp = Mat6d(wp.float64(0.0))
    Jc = Mat6d(wp.float64(0.0))
    for a in range(3):
        for b in range(3):
            Jp[a, b] = -RT[a, b]
            Jc[a, b] = RT[a, b]
            Jp[a, b + 3] = linear_p[a, b]
            Jc[a, b + 3] = linear_c[a, b]
            Jp[a + 3, b + 3] = angular_p[a, b]
            Jc[a + 3, b + 3] = angular_c[a, b]
    start = joint_constraint_start[j]
    weights = Vec6d(wp.float64(0.0))
    for a in range(6):
        idx = start + 1
        if a == 2:
            idx = start
        if a >= 3:
            idx = start + 2
        if a == 5:
            idx = start + 3
        weights[a] = wp.float64(joint_penalty_k[idx]) + wp.float64(joint_penalty_kd[idx]) / wp.float64(dt)
    Dp = Mat6d(wp.float64(0.0))
    Dc = Mat6d(wp.float64(0.0))
    U = Mat6d(wp.float64(0.0))
    for a in range(6):
        for b in range(6):
            x = wp.float64(wp.float64(0.0))
            y = wp.float64(wp.float64(0.0))
            z = wp.float64(wp.float64(0.0))
            for row in range(6):
                x += Jp[row, a] * weights[row] * Jp[row, b]
                y += Jc[row, a] * weights[row] * Jc[row, b]
                z += Jp[row, a] * weights[row] * Jc[row, b]
            Dp[a, b] = x
            Dc[a, b] = y
            U[a, b] = z
    diag_parent[j] = Dp
    diag_child[j] = Dc
    cross_block[j] = U
