import os
import itertools
import threading
from dataclasses import dataclass, fields
from pathlib import Path
import pdb
from typing import Callable, Optional, List

import yaml

import numpy as np
import cv2
import tyro
import imageio
from isaacsim import SimulationApp

from datastructs import StereoSample
import utils

from  . import transform_utils as tu
from . import familiarity as fam
from .prm.prm import PRM
from .ipl_utils import Plenoptic, PlanningRobot, CollisionChecker, find_prims
from .rollout_datastructs import Image, ObsAction, Step, SceneObj, RolloutCamera, SimWorld, Empty
# Note: EnsembleVarianceEstimator import removed — now handled inside familiarity.py

class IsaacSimWorld:
    def __init__(self, stage, world, sim_app, config, obj_registry):
        self.stage = stage
        self.sim_app = sim_app
        self.world = world

        self.config = config
        self.obj_registry = obj_registry

@dataclass
class Config:
    headless: bool = False
    scene_path: str = '/home/jeffk/Downloads/real_workbench_cluttered.usd'
    n_steps: int = 100
    e_cam_init_pos: tuple[float, float, float] = (-0.5018, 0.00, 0.25)

    near_corner: tuple[float, float, float] = (0.25, -0.25, 0.05)
    far_corner: tuple[float, float, float] = (0.65, 0.25, 0.25)  # going to be defined in the box coordinate frame
    robot_init_rot: tuple[float, float, float] = (90, 0, -90) # changed this
    robot_init_pose: tuple[float, float, float] = (0.65, 0.15, 0.15)

    ensemble_checkpoint_path: str = "visual-servo-rollout/prm/ensemble_variance/checkpoints"
    # Familiarity scorer selection. Threshold scale differs by scorer type:
    #   EnsembleVarianceFamiliarity: scores ~[-997, 3], threshold ~1.0
    #   ConditioningEnergyFamiliarity: scores are negative CE, threshold must be recalibrated
    familiarity_type: str = "EnsembleVarianceFamiliarity"
    familiarity_threshold: float = 1.0
    ff_repo_id: str = "TomNotch/familiarity-flow-onebox-8L"
    ff_checkpoint_filename: str = "onebox_8L.ckpt"
    ff_num_steps: int = 10
    step_size: float = 0.005

    debug: bool = False

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(path) as f:
            data = yaml.safe_load(f) or {}

        field_names = {f.name for f in fields(cls)}
        provided_fields = set(data.keys())
        missing_fields = field_names - provided_fields

        if missing_fields:
            raise ValueError(
                f"Missing required fields in YAML config: {sorted(missing_fields)}. "
                f"Provided fields: {sorted(provided_fields)}. "
                f"Required fields: {sorted(field_names)}."
            )

        return cls(**data)

class ObjRegistry:

    def __init__(self):
        self._scene_objs: List[SceneObj] = []

    def register(self, *scene_objs):
        self._scene_objs.extend(scene_objs)

    def getall(self, *classes):
        return [obj for obj in self._scene_objs if isinstance(obj, classes)]

def setup_isaacsim(config) -> IsaacSimWorld:
    simulation_app = SimulationApp({
        "headless": config.headless,
        "width": 1920,
        "height": 1080,
    }, experience=f"{os.path.expanduser('~')}/isaacsim/apps/isaacsim.exp.base.zero_delay.kit")
    global omni, rot_utils_np, rot_utils
    global World, GroundPlane, VisualCuboid, VisualCylinder, VisualCone, Camera
    global Sdf, UsdLux, UsdGeom, Gf, Usd
    global set_camera_view, robo, ru
    global rep, set_prim_visibility
    global get_current_stage
    global euler_angles_to_quat

    import omni.usd
    import isaacsim.core.utils.numpy.rotations as rot_utils_np
    import isaacsim.core.utils.rotations as rot_utils
    from isaacsim.core.api import World
    from isaacsim.core.api.objects.ground_plane import GroundPlane
    from isaacsim.core.api.objects import VisualCuboid, VisualCylinder, VisualCone
    from isaacsim.sensors.camera import Camera
    from pxr import Sdf, UsdLux, UsdGeom, Gf, Usd
    from isaacsim.core.utils.viewports import set_camera_view
    import omni.replicator.core as rep
    from omni.isaac.core.utils.prims import set_prim_visibility
    from omni.isaac.core.utils.stage import get_current_stage
    from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix

    from . import robot as robo
    from . import rollout_utils as ru

    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()

    world_prim = stage.DefinePrim("/World", "Xform")
    assert os.path.exists(config.scene_path)
    world_prim.GetReferences().AddReference(config.scene_path, "/World")
    distantLight = UsdLux.DistantLight.Define(stage, Sdf.Path("/DistantLight"))
    distantLight.CreateIntensityAttr(1000)
    domeLight = UsdLux.DomeLight.Define(stage, Sdf.Path("/DomeLight"))
    domeLight.CreateIntensityAttr(500)

    obj_registry = ObjRegistry()

    external_camera = (
            RolloutCamera(
                parent=SceneObj("/World", world_prim),
                name="external_camera"
            )
           .transform(
                translation=config.e_cam_init_pos,
                rotation=(82.72115958, 0.49073557, -82.08012841) #np.asarray([0.56425, 0.50051, -0.43144, -0.49494]),
            )

    )
    obj_registry.register(external_camera)

    pallet = (
            ru.pfind("LoadedPallet_0", stage)
            .transform(translation=(0., 0.4, 0.042), rotation=(0., -0.5, 0))
    )

    grasp_frame = (
            Empty(parent=pallet, name="grasp_frame")
            .transform(translation=(0, -pallet.width/2, 0), rotation=(0, 0, -90))
    )

    plenoptic = Plenoptic(lambda : ru.render_step(simulation_app))

    robot = PlanningRobot(
        name="planning_robot",
        parent=SceneObj("/World", world_prim),
        init_translation=config.robot_init_pose,
        init_rotation=config.robot_init_rot,
        step_size=config.step_size,
    )

    collision_checker = CollisionChecker(
        robot,
        *find_prims(world_prim, "LoadedPallet*"),
        *find_prims(world_prim, "obstacles*"),
        *find_prims(world_prim, "workbench*"),
    )

    if config.familiarity_type == "ConditioningEnergyFamiliarity":
        familiarity = fam.create(
            config.familiarity_type,
            repo_id=config.ff_repo_id,
            checkpoint_filename=config.ff_checkpoint_filename,
            num_steps=config.ff_num_steps,
        )
    else:
        familiarity = fam.create(
            config.familiarity_type,
            checkpoint_path=config.ensemble_checkpoint_path,
        )


    obj_registry.register(robot)

    sim_world = SimWorld(stage_units_in_meters=1.0)
    ru.physics_step(sim_world)
    ru.render_step(simulation_app)

    near = tu.transform(np.array(config.near_corner), ru.prim_local2world(grasp_frame))
    far = tu.transform(np.array(config.far_corner), ru.prim_local2world(grasp_frame))
    prm = PRM(
        q_dim=3,
        collision_checker=collision_checker,
        observation_fn=plenoptic,
        familiarity_fn=familiarity,
        familiarity_threshold=config.familiarity_threshold,
        bounds=[near, far],
    )

    robot.prm = prm

    return IsaacSimWorld(
        stage, sim_world, simulation_app, config, obj_registry
    )

def step_sim(world, keyboard_input: Optional["KeyboardFlags"]) -> Step:
    ru.hog(world.sim_app, keyboard_input) if keyboard_input else None

    ru.physics_step(world.world)
    ru.render_step(world.sim_app)
    vis_images = [ru.get_image(camera) for camera in world.obj_registry.getall(RolloutCamera)]

    robot_views = []
    for r in world.obj_registry.getall(PlanningRobot):
        obs, wp = robo.action_loop_once(r)
        robo.move(wp, r)
        robot_views.append(Image(obs.left_img, None, r.camera.path))

    return Step(vis_images + robot_views)

def main(config):

    world = setup_isaacsim(config)

    is_done, keyboard_input = ru.is_done(config, world)
    steps = []
    while not is_done():
        step_ = step_sim(world, keyboard_input)
        steps.append(step_)

    ru.videoify(steps)

    world.sim_app.close()

if __name__ == "__main__":
    config = tyro.cli(Config)
    main(config)
