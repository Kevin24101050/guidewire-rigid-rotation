# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Reused verbatim by AST from installed Newton 1.6.1 SolverVBD.
# This file contains only contact/joint history updates, no primal body solve.
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import (
    update_duals_body_body_contacts, update_duals_body_particle_contacts, update_duals_joint)
def update_duals(self, state_in, state_out, control, contacts, dt):
    model = self.model
    if contacts is not None and contacts.rigid_contact_max > 0:
        wp.launch(kernel=update_duals_body_body_contacts, dim=contacts.rigid_contact_max, inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1, contacts.rigid_contact_point0, contacts.rigid_contact_point1, contacts.rigid_contact_offset0, contacts.rigid_contact_offset1, contacts.rigid_contact_normal, contacts.rigid_contact_margin0, contacts.rigid_contact_margin1, model.shape_body, state_in.body_q, self.body_q_prev, self.body_body_contact_material_mu, self.body_body_contact_C0, self.rigid_contact_alpha, self.rigid_contact_hard, self.rigid_compliant_alm, self.body_body_contact_material_ke, self.body_body_contact_tangent_rho, self.body_body_contact_normal_rho, self.rigid_linear_beta, self.body_body_contact_penalty_k, self.body_body_contact_lambda], device=self.device)
    if contacts is not None and model.particle_count > 0:
        wp.launch(kernel=update_duals_body_particle_contacts, dim=contacts.soft_contact_max, inputs=[contacts.soft_contact_count, contacts.soft_contact_indices, contacts.soft_contact_shape, contacts.soft_contact_body_pos, contacts.soft_contact_normal, contacts.soft_contact_barycentric, state_in.particle_q, model.particle_radius, model.shape_body, model.shape_margin, state_in.body_q, self.body_particle_contact_material_ke, self.rigid_linear_beta, self.body_particle_contact_penalty_k], device=self.device)
    if model.joint_count > 0:
        wp.launch(kernel=update_duals_joint, dim=model.joint_count, inputs=[model.joint_type, model.joint_enabled, model.joint_parent, model.joint_child, model.joint_X_p, model.joint_X_c, model.joint_axis, self.joint_rod_rest_kb_local, self.joint_rod_rest_twist, model.joint_qd_start, model.joint_target_q_start, self.joint_constraint_start, state_in.body_q, self.body_q_prev, model.body_q, model.joint_dof_dim, self.joint_C0_lin, self.joint_C0_ang, self.joint_is_hard, self.rigid_joint_alpha, self.joint_material_k, self.joint_rho, self.rigid_compliant_alm, self.rigid_linear_beta, self.rigid_angular_beta, model.joint_target_ke, model.joint_target_kd, control.joint_target_q, control.joint_target_qd, model.joint_limit_lower, model.joint_limit_upper, model.joint_limit_ke, model.joint_limit_kd, self.joint_rest_angle, self.joint_drive_limit_support, dt, self.joint_penalty_k, self.joint_lambda_lin, self.joint_lambda_ang, self.joint_drive_lambda, self.joint_limit_lambda], device=self.device)
