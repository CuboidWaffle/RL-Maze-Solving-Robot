import pybullet as pb
import time

from sim_lib import sim, robot

instance_id = sim.setup(gui=True)

time.sleep(0.5)

robot_id = robot.setup(
    instance_id=instance_id,
    start_offset=[0, 0, 0.03],
    start_rot=0
)

time.sleep(0.1)

robot.instruct(
    instance_id=instance_id,
    robot_id=robot_id,
    dir=[0, 0],
    rot=1
)

time.sleep(0.1)
    
robot.instruct(
    instance_id=instance_id,
    robot_id=robot_id,
    dir=[0, 0],
    rot=-1
)

while True:

    time.sleep(2)

    robot.instruct(
        instance_id=instance_id,
        robot_id=robot_id,
        dir=[0, 1],
        rot=360
    )