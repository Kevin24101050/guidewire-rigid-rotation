"""Preserve exposed, environmental, inactive and reversed-order contacts."""
import unittest
import numpy as np
try:
    import warp as wp
    from guidewire_lab.wire_union_contact import remove_hidden_capsule_contacts
except ModuleNotFoundError as exc:
    if exc.name != 'warp':raise
    wp = None


@unittest.skipIf(wp is None, 'Warp is not installed')
class CapsuleUnionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.devices = ['cpu'] + [str(device) for device in wp.get_cuda_devices()]
        if len(cls.devices) == 1:
            print('SKIP GPU geometry checks: no CUDA device; CPU checks still run')

    def evaluate(self, device, shape0, shape1, point0, point1, normals, *, count=None, neighbor_x=0., neighbor_z=5.):
        def arr(value, dtype):return wp.array(value, dtype=dtype, device=device)
        s0, s1 = arr(shape0, int), arr(shape1, int)
        q = arr([[0,0,0,0,0,0,1], [neighbor_x,0,neighbor_z,0,0,0,1], [.8,0,0,0,0,0,1]], wp.transform)
        normals = np.asarray(normals, np.float32)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        rejected = wp.zeros(1, dtype=int, device=device)
        wp.launch(remove_hidden_capsule_contacts, dim=len(shape0), inputs=[
            arr([len(shape0) if count is None else count], int), s0, s1,
            arr([0,1,2,-1], int), arr([0,0,1,0], int), q,
            arr(point0, wp.vec3), arr(point1, wp.vec3), arr(normals, wp.vec3),
            arr([2.5,2.5], float), .445, 2, rejected], device=device)
        return s0.numpy(), s1.numpy(), int(rejected.numpy()[0])

    def test_hidden_cap_removed_but_shaft_and_outer_ends_survive(self):
        for device in self.devices:
            with self.subTest(device=device):
                a,b,count = self.evaluate(device, [0,0,0,1], [2]*4,
                    [[0,0,2.5],[0,0,0],[0,0,-2.5],[0,0,2.5]], [[0,0,0]]*4,
                    [[1,0,.04],[1,0,0],[0,0,-1],[0,0,1]])
                np.testing.assert_array_equal(a, [-1,0,0,1])
                np.testing.assert_array_equal(b, [-1,2,2,2])
                self.assertEqual(count, 1)

    def test_reversed_contact_order_has_same_result(self):
        for device in self.devices:
            with self.subTest(device=device):
                a,b,count = self.evaluate(device, [2]*4, [0,0,0,1], [[0,0,0]]*4,
                    [[0,0,2.5],[0,0,0],[0,0,-2.5],[0,0,2.5]],
                    [[-1,0,-.04],[-1,0,0],[0,0,1],[0,0,-1]])
                np.testing.assert_array_equal(a, [-1,2,2,2])
                np.testing.assert_array_equal(b, [-1,0,0,1])
                self.assertEqual(count, 1)

    def test_environment_contact_is_preserved(self):
        for device in self.devices:
            with self.subTest(device=device):
                a,b,count = self.evaluate(device, [0], [3], [[0,0,2.5]], [[0,0,0]], [[1,0,.04]])
                np.testing.assert_array_equal(a, [0])
                np.testing.assert_array_equal(b, [3])
                self.assertEqual(count, 0)

    def test_inactive_and_beyond_count_slots_are_preserved(self):
        for device in self.devices:
            with self.subTest(device=device):
                a,b,count = self.evaluate(device, [0,-1,0], [2]*3, [[0,0,2.5]]*3,
                    [[0,0,0]]*3, [[1,0,.04]]*3, count=1)
                np.testing.assert_array_equal(a, [-1,-1,0])
                np.testing.assert_array_equal(b, [-1,2,2])
                self.assertEqual(count, 1)

    def test_empty_buffer_is_untouched(self):
        for device in self.devices:
            with self.subTest(device=device):
                a,b,count = self.evaluate(device, [0], [2], [[0,0,2.5]], [[0,0,0]], [[1,0,.04]], count=0)
                np.testing.assert_array_equal(a, [0])
                np.testing.assert_array_equal(b, [2])
                self.assertEqual(count, 0)

    def test_exposed_cap_at_displaced_neighbor_is_preserved(self):
        for device in self.devices:
            for offset in [dict(neighbor_z=100.), dict(neighbor_x=-.2)]:
                with self.subTest(device=device, offset=offset):
                    a,b,count = self.evaluate(device, [0], [2], [[0,0,2.5]], [[0,0,0]], [[1,0,.04]], **offset)
                    np.testing.assert_array_equal(a, [0])
                    np.testing.assert_array_equal(b, [2])
                    self.assertEqual(count, 0)


if __name__ == '__main__':unittest.main(verbosity=2)
