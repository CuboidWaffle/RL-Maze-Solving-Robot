import math
import time

import pybullet as pb

from .config import *

# defines function for overwritting object properties of URDFs
def change_link_properties(*, object_id, changes, instance_id):

    # creates dictionary of links based on first value of name seperated by "/"
    # each entry contains a list of all the indecies coresponding to all links of the same name
    link_dict = {}
    for i in range(pb.getNumJoints(object_id, physicsClientId=instance_id)):
        k = pb.getJointInfo(object_id, i, physicsClientId=instance_id)[12].decode("utf-8").split("/")[0]
        v = pb.getJointInfo(object_id, i, physicsClientId=instance_id)[0]
        link_dict.setdefault(k, []).append(v)

    # changes the properties of each link in the input change_dict to their corresponding values
    for link_names, properties in changes.items():
        for link_i in link_dict[link_names]:
            pb.changeDynamics(
                bodyUniqueId=object_id,
                linkIndex=link_i,
                **properties,
                physicsClientId=instance_id
            )

# defines function for setting target movement of all wheels and simulating their movement until they arrive
def move(*, robot_id, instance_id, target_angles=[0, 0, 0], max_vel=0, kp=default_kp, kd=default_kd, angle_buffer=default_angle_buffer, stall_time=0.5, movement_threshold=0.001):

    pos = [pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)[0]]

    for i in range(0, 3):
        robot.motors[robot_id]["target_pos"][i] += target_angles[i]

    states = pb.getJointStates(robot_id, robot.motors[robot_id]["id"], instance_id)

    target_pos = [math.radians(i) for i in robot.motors[robot_id]["target_pos"]]
    start_pos = [s[0] for s in states]

    target_rot = [t - s for t, s in zip(target_pos, start_pos)]

    max_rot = max(map(abs, target_rot))

    if max_rot == 0:
        return pos

    time = max_rot / math.radians(max_vel)

    ref_vel = [r / time for r in target_rot]

    dt = pb.getPhysicsEngineParameters(physicsClientId=instance_id)["fixedTimeStep"]

    elapsed = 0.0
    stall_elapsed = [0.0, 0.0, 0.0]
    previous_pos = start_pos.copy()

    # repeat until all motors arrive at pos
    while True:

        # set camera above robot
        pb.resetDebugVisualizerCamera(
                        cameraDistance=camera_dist,
                        cameraYaw=0,
                        cameraPitch=-70,
                        cameraTargetPosition=pb.getBasePositionAndOrientation(robot_id,physicsClientId=instance_id)[0],
                        physicsClientId=instance_id
                    )

        states = pb.getJointStates(robot_id, robot.motors[robot_id]["id"], physicsClientId=instance_id)

        actual_pos = [s[0] for s in states]
        actual_vel = [s[1] for s in states]

        errors = [target - actual for target, actual in zip(target_pos, actual_pos)]

        for i in range(3):
            m = abs(actual_pos[i] - previous_pos[i])
            if abs(errors[i]) > angle_buffer:
                if m < movement_threshold:
                    stall_elapsed[i] += dt
                else:
                    stall_elapsed[i] = 0.0

            else:
                stall_elapsed[i] = 0.0

            previous_pos[i] = actual_pos[i]

        if all(abs(error) <= angle_buffer for error in errors) or any(t >= stall_time for t in stall_elapsed):
            break

        progress = min(elapsed / time, 1.0)

        ref_pos = [s + r * progress for s, r in zip(start_pos, target_rot)]

        # PD controller
        ff = ref_vel if progress < 1.0 else [0.0] * 3
        vel = [f + kp * (rp - p) - kd * v for f, rp, p, v in zip(ff, ref_pos, actual_pos, actual_vel)]

        # move motors
        pb.setJointMotorControlArray(
            bodyUniqueId=robot_id,
            jointIndices=robot.motors[robot_id]["id"],
            controlMode=pb.VELOCITY_CONTROL,
            targetVelocities=vel,
            forces=[wheel_force] * 3,
            physicsClientId=instance_id
        )

        pb.stepSimulation(physicsClientId=instance_id)

        pos.append(pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)[0])

        elapsed += dt

    # stop motors
    pb.setJointMotorControlArray(
    bodyUniqueId=robot_id,
    jointIndices=robot.motors[robot_id]["id"],
    controlMode=pb.VELOCITY_CONTROL,
    targetVelocities=[0.0] * 3,
    forces=[wheel_force] * 3,
    physicsClientId=instance_id
    )

    return pos

    
# defines class for maniging and controlling robot inside simulation
class robot:

    motors = {}

    # defines function for setting up robot
    @staticmethod
    def setup(*, instance_id, start_tile=default_start_tile, start_offset=[0,0,0], start_rot=0, file=default_robot_file):
        # import robot and adjust properties
        robot_id = pb.loadURDF(
            file,
            [
                start_offset[0] + start_tile[0]*tile_size + tile_size/2,
                start_offset[1] + start_tile[1]*tile_size + tile_size/2,
                start_offset[2]
            ],
            pb.getQuaternionFromEuler([0, 0, math.radians(start_rot)]),
            useFixedBase=False,
            physicsClientId=instance_id
            )
        change_link_properties(object_id=robot_id, changes=robot_properties, instance_id=instance_id)

        # find the index of each motor

        robot.motors[robot_id] = {
            "id": [None, None, None],
            "target_pos": [0, 0, 0]
        }

        for i in range(pb.getNumJoints(robot_id, physicsClientId=instance_id)):
            motor_name = pb.getJointInfo(robot_id, i, physicsClientId=instance_id)[12].decode("utf-8")
            i = pb.getJointInfo(robot_id, i, physicsClientId=instance_id)[0]
            match motor_name:
                case "wheel/1":
                    robot.motors[robot_id]["id"][0] = i
                case "wheel/2":
                    robot.motors[robot_id]["id"][1] = i
                case "wheel/3":
                    robot.motors[robot_id]["id"][2] = i

        return robot_id

    @staticmethod
    def instruct(*, instance_id, robot_id, dir=[0,0], rot=0):

        # list of all positions after each sim step
        pos = []

        target_rot = [wheel_dist_circ / wheel_circ * rot] * 3 * turn_slip
        pos.extend(move(robot_id=robot_id, instance_id=instance_id, target_angles=target_rot, max_vel=max_wheel_vel))

        target_dir = [(-math.sin(math.radians(angle)) * dir[0] + math.cos(math.radians(angle)) * dir[1]) * 360 * 1000 * move_slip / wheel_circ for angle in wheel_angle]
        pos.extend(move(robot_id=robot_id, instance_id=instance_id, target_angles=target_dir, max_vel=max_wheel_vel))

        return pos


    @staticmethod
    def sensors(*, instance_id, robot_id):
        pos, rot = pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)

        values = []

        for a in sensor_angle:
            
            ray_dir = pb.rotateVector(
                    rot,
                    [
                        -math.sin(math.radians(a)),
                        math.cos(math.radians(a)),
                        0
                    ]
            )

            ray_pos_centre = pb.multiplyTransforms(
                pos,
                rot,
                [0, 0, sensor_hight_offset],
                pb.getQuaternionFromEuler([0, 0, math.radians(a)]),
                physicsClientId=instance_id
            )[0]

            ray_pos = [ray_pos_centre[i] + ray_dir[i] * sensor_distance_offset for i in range(3)]

            ray_end = [ray_pos[i] + ray_dir[i] * sensor_max_dist for i in range(3)]

            r = pb.rayTest(ray_pos, ray_end, physicsClientId=instance_id)[0]

            hit_obj = r[0]
            hit_f = r[2]

            if hit_obj == -1:
                hit_f = 1
            
            dist = hit_f * sensor_max_dist

            # debug
            hit_pos = r[3]
            pb.addUserDebugLine(
                ray_pos,
                hit_pos,
                [0, a/360, 0],
                lineWidth=3,
                lifeTime=0,
                physicsClientId=instance_id
            )

            values.append(dist/4)

        return  values
