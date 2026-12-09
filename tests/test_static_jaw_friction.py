import unittest
import numpy as np
try:
    import warp as wp
    from guidewire_lab.wire.static_jaw_friction import clear_sticking_tangents,update_sticking_tangents
    from guidewire_lab.wire._native_contact64 import evaluate_rigid_contact_from_collision_fp64
except ModuleNotFoundError as exc:
    if exc.name!='warp':raise
    wp=None

if wp is not None:
    @wp.kernel
    def contact_pair_balance(q:wp.array[wp.transformd],com:wp.array[wp.vec3d],shared:int,out:wp.array[wp.vec3d]):
        z=wp.vec3d(wp.float64(0.))
        fa,ta,h0,h1,h2,fb,tb,h3,h4,h5=evaluate_rigid_contact_from_collision_fp64(
            0,1,q,q,com,z,wp.vec3d(wp.float64(-.35),wp.float64(0.),wp.float64(0.)),
            wp.vec3d(wp.float64(.445),wp.float64(0.),wp.float64(0.)),z,wp.vec3d(wp.float64(1.),wp.float64(0.),wp.float64(0.)),
            wp.float64(.02),wp.float64(5000.),wp.float64(5000.),wp.float64(5000.),wp.float64(0.),
            wp.vec3d(wp.float64(0.),wp.float64(1.),wp.float64(0.)),wp.float64(.05),wp.float64(.00005),1,0,wp.float64(1./600.),z,shared)
        out[0]=ta+tb+wp.cross(wp.transform_get_translation(q[0]),fa)+wp.cross(wp.transform_get_translation(q[1]),fb)


@unittest.skipIf(wp is None,'Warp is not installed')
class StaticJawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init();cls.devices=['cpu']+[str(d) for d in wp.get_cuda_devices()]

    def evaluate(self,device,*,mu=.5,gap=-.1,steps=1,selected=True,reverse=False,release=None):
        def arr(x,dtype):return wp.array(x,dtype=dtype,device=device)
        q=arr([[0,0,0,0,0,0,1],[1+gap,.01,0,0,0,0,1]],wp.transformd)
        previous=arr([[0,0,0,0,0,0,1],[1+gap,0,0,0,0,0,1]],wp.transformd)
        history=wp.zeros(1,dtype=wp.vec3d,device=device);output=wp.zeros(1,dtype=wp.vec3,device=device)
        args=[arr([1],int),arr([1 if reverse else 0],int),arr([0 if reverse else 1],int),
            arr([0,int(selected)],int),arr([0,1],int),q,previous,
            arr([[0,0,0]],wp.vec3),arr([[0,0,0]],wp.vec3),arr([[0,0,0]],wp.vec3),arr([[0,0,0]],wp.vec3),
            arr([[-1 if reverse else 1,0,0]],wp.vec3),arr([1.],float),arr([0.],float),arr([10.],float),arr([mu],float),history,output]
        initial=q.numpy().copy()
        for _ in range(steps):wp.launch(update_sticking_tangents,dim=1,inputs=args,device=device)
        np.testing.assert_array_equal(q.numpy(),initial)
        if release:
            self.assertGreater(np.linalg.norm(output.numpy()[0]),0.)
            if release=='zero_mu':args[15].assign([0.])
            else:
                value=q.numpy();value[1,0]=2.;q.assign(value)
            wp.launch(update_sticking_tangents,dim=1,inputs=args,device=device)
        return output.numpy()[0]

    def test_sticking_force_builds_without_prescribing_body_state(self):
        for d in self.devices:
            with self.subTest(device=d):np.testing.assert_allclose(self.evaluate(d,steps=3),[0,-.3,0],atol=1e-7)

    def test_overload_remains_inside_coulomb_cone(self):
        for d in self.devices:
            with self.subTest(device=d):np.testing.assert_allclose(self.evaluate(d,steps=20),[0,-.5,0],atol=1e-7)

    def test_zero_friction_cannot_hold(self):
        for d in self.devices:
            with self.subTest(device=d):np.testing.assert_array_equal(self.evaluate(d,mu=0.,steps=20),[0,0,0])

    def test_step_restart_clears_only_current_jaw_multipliers(self):
        for d in self.devices:
            with self.subTest(device=d):
                arr=lambda x,t:wp.array(x,dtype=t,device=d)
                output=arr([[1,2,3]]*4,wp.vec3)
                wp.launch(clear_sticking_tangents,dim=4,inputs=[arr([3],int),arr([0,0,1,0],int),
                    arr([1,0,0,1],int),arr([0,1],int),output],device=d)
                np.testing.assert_array_equal(output.numpy(),[[0,0,0],[1,2,3],[0,0,0],[1,2,3]])

    def test_open_contact_cannot_hold(self):
        for d in self.devices:
            with self.subTest(device=d):np.testing.assert_array_equal(self.evaluate(d,gap=.01,steps=20),[0,0,0])

    def test_release_clears_existing_friction_history(self):
        for d in self.devices:
            for release in ['zero_mu','separate']:
                with self.subTest(device=d,release=release):
                    np.testing.assert_array_equal(self.evaluate(d,steps=3,release=release),[0,0,0])

    def test_reversed_contact_order_and_shape_selection(self):
        for d in self.devices:
            with self.subTest(device=d):
                np.testing.assert_allclose(self.evaluate(d,reverse=True),[0,.1,0],atol=1e-7)
                np.testing.assert_array_equal(self.evaluate(d,selected=False,steps=20),[0,0,0])

    def test_penetrated_pair_uses_one_point_for_angular_momentum(self):
        for d in self.devices:
            with self.subTest(device=d):
                q=wp.array([[0,0,0,0,0,0,1],[.775,0,0,0,0,0,1]],dtype=wp.transformd,device=d)
                com=wp.zeros(2,dtype=wp.vec3d,device=d);out=wp.zeros(1,dtype=wp.vec3d,device=d)
                wp.launch(contact_pair_balance,dim=1,inputs=[q,com,0,out],device=d)
                self.assertGreater(np.linalg.norm(out.numpy()[0]),.01)
                wp.launch(contact_pair_balance,dim=1,inputs=[q,com,1,out],device=d)
                np.testing.assert_allclose(out.numpy()[0],[0,0,0],atol=1e-12)

    def test_common_rigid_rotation_does_not_create_false_slip(self):
        for d in self.devices:
            with self.subTest(device=d):
                a=.1;c=np.cos(a);s=np.sin(a);rot=[0,0,np.sin(a/2),np.cos(a/2)]
                arr=lambda x,t:wp.array(x,dtype=t,device=d)
                q=arr([[0,0,0,*rot],[.775*c,.775*s,0,*rot]],wp.transformd)
                previous=arr([[0,0,0,0,0,0,1],[.775,0,0,0,0,0,1]],wp.transformd)
                history=wp.zeros(1,dtype=wp.vec3d,device=d);output=wp.zeros(1,dtype=wp.vec3,device=d)
                wp.launch(update_sticking_tangents,dim=1,inputs=[arr([1],int),arr([0],int),arr([1],int),arr([0,1],int),
                    arr([0,1],int),q,previous,arr([[0,0,0]],wp.vec3),arr([[-.35,0,0]],wp.vec3),
                    arr([[.445,0,0]],wp.vec3),arr([[0,0,0]],wp.vec3),arr([[c,s,0]],wp.vec3),arr([.445],float),arr([0.],float),
                    arr([5000.],float),arr([.05],float),history,output],device=d)
                np.testing.assert_allclose(output.numpy()[0],[0,0,0],atol=1e-8)


if __name__=='__main__':unittest.main()
