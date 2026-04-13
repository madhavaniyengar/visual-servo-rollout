from fnmatch import fnmatch
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from datastructs import StereoSample

from .rollout_datastructs import SceneObj
from . import rollout_utils as ru
from . import transform_utils as tu


def _as_prim(obj):
    from pxr import Usd
    if isinstance(obj, SceneObj):
        return obj.prim
    if isinstance(obj, Usd.Prim):
        return obj
    raise TypeError(f"Expected SceneObj or Usd.Prim, got {type(obj).__name__}")

def apply_collision(obj, mesh_approximation="convexHull"):
    from pxr import UsdPhysics, UsdGeom, PhysxSchema
    prim = _as_prim(obj)
    if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Gprim):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        PhysxSchema.PhysxCollisionAPI.Apply(prim)
    if prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(mesh_approximation)

def find_prims(root, pattern="*"):
    from pxr import Usd
    matches = [prim for prim in Usd.PrimRange(_as_prim(root)) if fnmatch(prim.GetName(), pattern)]
    if not matches:
        raise ValueError(f"No prims matching '{pattern}' found under {_as_prim(root).GetPath()}")
    return matches


def bounding_half_extents(obj):
    from pxr import UsdGeom, Usd
    prim = _as_prim(obj)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    extent = bbox.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
    return (extent[0] / 2, extent[1] / 2, extent[2] / 2)


class CollisionChecker:
    def __init__(self, query_obj, *scene_objs):
        self._half_extents = bounding_half_extents(query_obj)
        for obj in scene_objs:
            apply_collision(obj)

    def __call__(self, position):
        import carb
        from omni.physx import get_physx_scene_query_interface
        hits = []
        def on_hit(hit):
            hits.append(hit)
            return True
        get_physx_scene_query_interface().overlap_box(
            carb.Float3(*self._half_extents),
            carb.Float3(*position),
            carb.Float4(0, 0, 0, 1),
            on_hit, False,
        )
        return len(hits) > 0


class Plenoptic:
    def __init__(self, render_closure: Callable):
        from .hardwares import ZedMini
        self._camera = ZedMini("plenoptic", "/World", frequency=-1)
        self.render = render_closure

    _default_rotation = Rotation.align_vectors(
        [[0, -1, 0]],  # target: camera z-axis should point along world y
        [[0, 0, 1]],  # source: camera z-axis
    )[0].as_euler('xyz', degrees=True)

    def __call__(self, position: np.ndarray, rotation: np.ndarray = None):
        # if rotation is None:
        #     rotation = self._default_rotation
        self._camera.transform(position, rotation)
        self.render()
        return ru.get_image_zed(self._camera)


class PlanningRobot(SceneObj):
    def __init__(self, name, parent, init_translation, init_rotation, step_size=0.005):
        from datagen2_isaacsim.isaac_utils import create_empty
        self.path = f"{parent.path}/{name}"
        self.empty = create_empty(name, parent.path)
        super().__init__(self.path, self.empty)
        self.name = name
        self.step_size = step_size
        self.transform(init_translation, init_rotation)
        self.prm = None
        self._current_target = None

        from .hardwares import ZedMini
        self.camera = (
            ZedMini("camera", parent_path=self.path, frequency=-1)
            .transform(rotation=(0., 0., -90.))
        )

        from isaacsim.core.api.objects import VisualCuboid
        self.body = VisualCuboid(
            prim_path=f"{self.path}/body",
            name="planning_robot_body",
            size=0.025,
            color=np.array([0, 0, 255]),
        )

    def _world_pos(self):
        return tu.get_translation(ru.prim_local2world(self))

    def _reached(self, pos, target):
        return np.linalg.norm(target - pos) <= self.step_size

    def next_waypoint_func(self, obs: StereoSample):
        if not self.prm.initialized:
            self.prm.init(start_pt=self._world_pos())
            if not self.prm.exhausted:
                self._current_target = self.prm.pop()
                print(f"PRM path ready: {len(self.prm._waypoint_queue) + 1} waypoints")
            else:
                self._current_target = self._world_pos()
                print("PRM found no path")
                return self._current_target

        return self._current_target

    @property
    def path_complete(self):
        if self._current_target is None:
            return False
        return self.prm.exhausted and self._reached(self._world_pos(), self._current_target)
