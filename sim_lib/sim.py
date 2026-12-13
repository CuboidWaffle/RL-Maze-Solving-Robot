from scipy.spatial.transform import Rotation as r
import math
import time

import pybullet as pb
import pybullet_data

from .config import *

# defines class for managing simulation environments
class sim:
    # defines function for setting up sim environment
    @staticmethod
    def setup(*, gui=False):
        # create and configure environment
        instance_id = pb.connect(pb.GUI if gui else pb.DIRECT)
        pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0, physicsClientId=instance_id)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=instance_id)
        pb.resetSimulation(physicsClientId=instance_id)
        pb.setGravity(gravity[0], gravity[1], gravity[2], instance_id)
        pb.setRealTimeSimulation(0, instance_id)
        pb.setTimeStep(step_time, instance_id)
        pb.setPhysicsEngineParameter(numSubSteps=4, physicsClientId=instance_id)

        # imports and sets up ground plane
        plane_id = pb.loadURDF("plane.urdf", [0,0,0], [0,0,0,1], physicsClientId=instance_id)
        pb.changeDynamics(physicsClientId=instance_id, bodyUniqueId=plane_id, linkIndex=-1, restitution=0.8)

        return instance_id