import json,math,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from guidewire_lab.torquer_mechanism import evaluate_cap,tool_pose_to_world,four_jaw_proxy_poses,bore_proxy_poses


class MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=json.loads((Path(__file__).resolve().parents[1]/'assets/current/torquer_parameters.json').read_text())['source_config']
        cls.frame=Rotation.from_matrix([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])

    def test_screw_and_cam_geometry(self):
        p=self.source
        self.assertAlmostEqual(evaluate_cap(-2*math.pi,p).thread_feed_m,-p['pitch_m'])
        opened=evaluate_cap(0.,p);closed=evaluate_cap(-6.09290316166749,p)
        self.assertEqual(opened.target_total_normal_N,0.)
        self.assertGreater(opened.jaw_inner_radius_m,p['wire_radius_m'])
        self.assertLess(closed.jaw_inner_radius_m,p['wire_radius_m'])
        self.assertAlmostEqual(closed.target_total_normal_N,.38248985079062037,places=9)

    def test_native_axis_and_proxy_round_trip(self):
        native=np.array([.01,.02,.03,0.,0.,0.,1.]);origin=np.array([.1,.2,.3])
        world=tool_pose_to_world(native,self.frame,origin)
        poses=four_jaw_proxy_poses(world,.0005)
        centers=self.frame.inv().apply(poses[:,:3]-origin)
        np.testing.assert_allclose(centers[:,2],native[2],atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(centers[:,:2]-native[:2],axis=1),.00085,atol=1e-12)
        axes=Rotation.from_quat(poses[:,3:]).apply(np.tile([0.,0.,1.],(4,1)))
        np.testing.assert_allclose(axes,np.tile([0.,1.,0.],(4,1)),atol=1e-12)

    def test_bore_hole_is_not_filled(self):
        tool=np.array([0.,0.,0.,0.,0.,0.,1.]);radius=self.source['body_bore_radius_m']
        poses,extent=bore_proxy_poses(tool,radius)
        for pose in poses:
            local=Rotation.from_quat(pose[3:]).inv().apply(tool[:3]-pose[:3])
            self.assertGreater(abs(local[0])-extent[0],radius-1e-12)


if __name__=='__main__':unittest.main()
