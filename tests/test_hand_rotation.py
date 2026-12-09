import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from guidewire_lab.hand_rotation import material_spin,clamp_tracking
from guidewire_lab.cli import load_config
from guidewire_lab.validation import validate_config


class RotationMeasurementTests(unittest.TestCase):
    def test_bending_is_not_reported_as_axial_spin(self):
        reference=Rotation.from_euler('xyz',[.3,.7,-.5])
        bent=reference*Rotation.from_euler('x',.6)
        self.assertAlmostEqual(float(material_spin(reference.as_quat(),bent.as_quat())),0.)

    def test_twist_is_measured_in_material_frame(self):
        reference=Rotation.from_euler('xyz',[[.3,.7,-.5],[-.8,.1,.2]])
        current=reference*Rotation.from_rotvec([[0,0,.25],[0,0,-.4]])
        np.testing.assert_allclose(material_spin(reference.as_quat(),current.as_quat()),[.25,-.4],atol=1e-12)
        np.testing.assert_allclose(material_spin(reference.as_quat(),-current.as_quat()),[.25,-.4],atol=1e-12)

    def test_hand_profile_and_invalid_inputs(self):
        cfg=load_config('hand_rotation');validate_config(cfg)
        validate_config(load_config('hand_rotation_free_wire'))
        for change in [dict(duration_s=2),dict(hand_rotation_degrees=0),dict(hand_rotation_degrees=50),dict(hand_tool_mu=-.1),dict(physx_substeps=0),dict(wire_friction_epsilon_m_s=0),dict(wire_friction_epsilon_m_s=float('nan')),dict(jaw_static_friction=1),dict(rigid_contact_hard=True),dict(jaw_contact_pair_mu=.6)]:
            with self.subTest(change=change),self.assertRaises(ValueError):validate_config(dict(cfg,**change))

    def test_same_material_element_tracks_entire_rotation(self):
        rows=[dict(time_s=t,tool_rotation_from_hold_rad=a,wire_clamp_spin_rad=a) for t,a in [(3.,0.),(5.,.1),(7.5,.2),(9.,.2)]]
        result=clamp_tracking(rows)
        self.assertTrue(result['tracking_passed']);self.assertTrue(result['hold_passed'])

    def test_old_two_thirds_rotation_is_rejected(self):
        rows=[dict(time_s=t,tool_rotation_from_hold_rad=a,wire_clamp_spin_rad=a*.67) for t,a in [(3.,0.),(5.,.1),(7.5,.2),(9.,.2)]]
        self.assertFalse(clamp_tracking(rows)['tracking_passed'])

    def test_hold_creep_is_checked_separately(self):
        rows=[dict(time_s=t,tool_rotation_from_hold_rad=.2,wire_clamp_spin_rad=.2+np.deg2rad(e)) for t,e in [(3.,0.),(7.5,-.04),(8.,0.),(9.,.04)]]
        result=clamp_tracking(rows)
        self.assertTrue(result['tracking_passed']);self.assertFalse(result['hold_passed'])

    def test_missing_tracking_data_is_not_a_pass(self):
        self.assertFalse(clamp_tracking([])['tracking_passed'])


if __name__=='__main__':unittest.main()
