"""Optional bpy integration tests. Run in an isolated Python process."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("bpy"), "requires Blender Python")
class BlenderGuideTest(unittest.TestCase):
    def test_excluded_plate_occludes_wall_and_tree_agrees_with_scene(self):
        import bpy

        from realizer.film_blender_guide import plate_coverage, static_cast
        from realizer.film_camera_data import correspondences

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        bpy.ops.mesh.primitive_cube_add(location=(0, 3, 1))
        wall = bpy.context.object
        wall.scale = (10, 0.1, 10)
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1))
        plate = bpy.context.object
        plate.scale = (0.65, 0.05, 2)
        bpy.context.view_layer.update()
        poses = [(1, (0, -4, 1), (0, 0, 1)), (2, (1, -4, 1), (1, 0, 1))]
        cast = static_cast()
        start, end = plate_coverage(cast, poses, 29, {plate.name})
        self.assertEqual(start[6][10], 1)
        self.assertEqual(end[6][10], 0)
        self.assertEqual(start[6][0], 0)
        full = correspondences(scene, poses, 29, cast=cast)
        direct = correspondences(scene, poses, 29, exclude={plate.name})
        tree = correspondences(scene, poses, 29, exclude={plate.name}, cast=cast)
        self.assertLess(len(tree), len(full))
        self.assertEqual([r[:2] for r in direct], [r[:2] for r in tree])
        for a, b in zip(direct, tree, strict=True):
            self.assertGreater(a[4], 6)
            self.assertGreater(abs(a[0] - 0.5), 0.12)
            for x, y in zip(a, b, strict=True):
                self.assertAlmostEqual(x, y, places=4)


if __name__ == "__main__":
    unittest.main()
