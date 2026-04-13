import pdb
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Tuple

from pxr import UsdGeom, Usd
import numpy as np
from isaacsim.core.api.objects import VisualCuboid
import torchvision.transforms.v2 as v2


from datagen2_isaacsim.isaac_utils import create_empty, set_transform
from datastructs import StereoSample

from .hardwares import ZedMini
from .rollout_datastructs import Observation, ObsAction, Action, Image, SceneObj
from . import transform_utils
from . import rollout_utils as ru
from . import transform_utils as tu


# -----------------------------------------------------------------------------
# Arrow Drawing (mechanism)
# -----------------------------------------------------------------------------

@dataclass
class ArrowSpec:
    """Specification for a single debug arrow."""
    origin: np.ndarray
    direction: np.ndarray
    color: Tuple[float, float, float, float] = (1., 0., 0., 1.)  # RGBA
    thickness: float = 3.0

    def draw(self, debug_draw_interface):
        end = (self.origin + self.direction)
        debug_draw_interface.draw_lines([self.origin], [end], [self.color], [self.thickness])

@dataclass
class PointSpec:
    origin: np.ndarray
    color: Tuple[float, float, float, float] = (1., 0., 0., 1.)
    thickness: float = 3.0

    def draw(self, debug_draw_interface):
        debug_draw_interface.draw_points([self.origin], [self.color], [self.thickness])


class DebugTarget(SceneObj):
    def __init__(self, name, parent, color, thickness):
        self.path = f"{parent.path}/{name}"
        super().__init__(self.path, None)
        self.name = name
        self.parent = parent
        self.color = color
        self.thickness = thickness
        self.translation = (0, 0, 0)
        self.rotation = (0, 0, 0)
        self.transform(translation=self.translation, rotation=self.rotation)

    def transform(self, translation=None, rotation=None):
        self.translation = translation
        self.rotation = rotation

        parent2world = ru.prim_local2world(self.parent)
        self2parent = transform_utils.create_se3(translation=self.translation, active_euler=self.rotation)
        self2world = self2parent @ parent2world
        pose_world = transform_utils.get_translation(self2world)

        DebugRegistry.get().draw(
                self.name, PointSpec(pose_world, self.color, self.thickness)
        )
        return self

    def hide(self):
        DebugRegistry.get().hide(self.name)

    def unhide(self):
        self.transform(self.translation, self.rotation)

class DebugRegistry:
    """Global registry for debug arrows. Coordinates the singleton debug_draw interface."""
    _instance = None

    def __init__(self):
        self._db_objs: Dict[str, ArrowSpec | PointSpec] = {}
        from isaacsim.util.debug_draw import _debug_draw
        self._draw_iface = _debug_draw.acquire_debug_draw_interface()

    @classmethod
    def get(cls) -> "DebugRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def draw(self, key: str, spec: ArrowSpec | PointSpec):
        self._db_objs[key] = spec
        self._redraw_all()

    def hide(self, key: str):
        self._db_objs.pop(key, None)
        self._redraw_all()

    def _redraw_all(self):
        self._draw_iface.clear_lines()
        self._draw_iface.clear_points()
        [spec.draw(self._draw_iface) for spec in self._db_objs.values()]

# -----------------------------------------------------------------------------
# Robot
# -----------------------------------------------------------------------------
class ChainedPolicy:
    def __init__(self, *policy_objects):
        self._policies = policy_objects

    def __call__(self, direction):
        for p in self._policies:
            direction = p(direction)

        return direction

class ChainedPolicyFactory:
    def __init__(self):
        self._policy_factories = []

    def append(self, *factories):
        self._policy_factories += factories

    def __call__(self):
        return ChainedPolicy(*(factory() for factory in self._policy_factories))

class IdentityDirectionPolicy:
    def __call__(self, direction):
        return direction

class MovingAvgDirectionPolicy:
    def __init__(self, maxlen):
        self.buffer = deque(maxlen=maxlen)

    def __call__(self, direction: np.ndarray):
        self.buffer.append(direction)
        return np.array(self.buffer).mean(axis=0)

class TransformDirectionPolicy:
    def __init__(self, translation, rotation):
        self._translation = translation
        self._rotation = rotation

    def __call__(self, direction):

        if self._translation:
            direction = direction + self._translation
        if self._rotation:
            direction = np.dot(self._rotation, direction)

        return direction

class Robot(SceneObj):

    def __init__(self, name, parent: SceneObj, init_translation, init_rotation, offset_model, direction_policy, step_size, *, visualize_direction: bool):
        self.path = f"{parent.path}/{name}"
        self.empty = create_empty(name, parent.path)
        super().__init__(self.path, self.empty)
        self.name = name
        self.next_waypoint_func = offset_model
        self.step_size = step_size
        self.transform(init_translation, init_rotation)

        self.last_direction = None

        self.camera = (
                ZedMini("camera", parent_path=self.path, frequency=-1)
                # .transform(rotation=(0., 0., -90.)) # robot pose axes are now aligned with
                                                        # camera axes
        )

        self.direction_policy = direction_policy
        self.visualize_direction = visualize_direction
        self.body = VisualCuboid(
            prim_path=f"{self.path}/body",
            name="camera_body",
            size=0.025,
            color=np.array([0, 255, 0]),
        )

    def hide(self):
        super().hide()
        if self.visualize_direction:
            DebugRegistry.get().hide(self.name)

    def unhide(self):
        super().unhide()


def get_obs(robot) -> StereoSample:
    return ru.get_image_zed(robot.camera)

def move(target, robot):
    current_pos = tu.get_translation(ru.prim_local2parent(robot))
    robot.transform(translation=target)
    print(current_pos)
    print(target)
    pdb.set_trace()

def action_loop_once(robot):
    obs = get_obs(robot)
    next_wp = robot.next_waypoint_func(obs)

    return obs, next_wp

