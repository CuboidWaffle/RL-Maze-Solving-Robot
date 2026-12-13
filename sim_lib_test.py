import pybullet as pb
import time
import random


from sim_lib import sim, robot, maze, config
import math

instance_id = sim.setup(gui=True)

robot_id = robot.setup(
    instance_id=instance_id,
    start_offset=[0, 0, 0.03],
    start_tile=[0,0]
)

robot.instruct(robot_id=robot_id, instance_id=instance_id, dir=[0,1])
robot.instruct(robot_id=robot_id, instance_id=instance_id, rot=360)

time.sleep(80)

#pb.disconnect(instance_id=instance_id)
