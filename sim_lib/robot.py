# --- imports ---

# import basic libraries
import math

# import physics library
import pybullet as pb

# import configs
from .config import *


# --- definitions ---

# define function for overwritting object properties of URDFs
def change_link_properties(*, object_id, changes, instance_id):

    # create dictionary of links based on first value of name seperated by "/"
    # each entry contains a list of all the indecies coresponding to all links of the same name
    link_dict = {}
    for i in range(pb.getNumJoints(object_id, physicsClientId=instance_id)):
        k = pb.getJointInfo(object_id, i, physicsClientId=instance_id)[12].decode("utf-8").split("/")[0]
        v = pb.getJointInfo(object_id, i, physicsClientId=instance_id)[0]
        link_dict.setdefault(k, []).append(v)

    # change the properties of each link in the input change dictionary to their corresponding values
    for link_names, properties in changes.items():
        for link_i in link_dict[link_names]:
            pb.changeDynamics(
                bodyUniqueId=object_id,
                linkIndex=link_i,
                **properties,
                physicsClientId=instance_id
            )

# define function for setting target movement of all wheels and simulating their movement until they arrive at desired position
def move(*, robot_id, instance_id, target_angles=[0, 0, 0], max_vel=0, kp=default_kp, kd=default_kd, angle_buffer=default_angle_buffer, stall_time=0.5, movement_threshold=0.001):
    # get angle of wheels
    pos = [pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)[0]]
    # get desired angle
    for i in range(0, 3):
        robot.motors[robot_id]["target_pos"][i] += target_angles[i]
    # get joint state of wheels
    states = pb.getJointStates(robot_id, robot.motors[robot_id]["id"], instance_id)
    # get desired angle in radians
    target_pos = [math.radians(i) for i in robot.motors[robot_id]["target_pos"]]
    # get angle wheel started at
    start_pos = [s[0] for s in states]
    # get amount of rotation desired
    target_rot = [t - s for t, s in zip(target_pos, start_pos)]
    # get the largest amount of rotation a wheel will have to perform
    max_rot = max(map(abs, target_rot))

    # quit if no movement is required
    if max_rot == 0:
        return pos

    # determine estimate time to complete rotation
    time = max_rot / math.radians(max_vel)
    # determine refrence velocity
    ref_vel = [r / time for r in target_rot]

    dt = pb.getPhysicsEngineParameters(physicsClientId=instance_id)["fixedTimeStep"]

    elapsed = 0.0
    stall_elapsed = [0.0, 0.0, 0.0]
    previous_pos = start_pos.copy()

    # repeat until all motors arrive at pos
    while True:

        # set camera above robot (commented out because its a wast of processing without gui)
        #pb.resetDebugVisualizerCamera(
        #    cameraDistance=camera_dist,
        #    cameraYaw=0,
        #    cameraPitch=-70,
        #    cameraTargetPosition=pb.getBasePositionAndOrientation(robot_id,physicsClientId=instance_id)[0],
        #    physicsClientId=instance_id
        #)

        # get joint states
        states = pb.getJointStates(robot_id, robot.motors[robot_id]["id"], physicsClientId=instance_id)

        # get the real angle and velocity from the state
        actual_pos = [s[0] for s in states]
        actual_vel = [s[1] for s in states]

        # get errors from desired angle
        errors = [target - actual for target, actual in zip(target_pos, actual_pos)]

        # break movement if wheel gets stuck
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

        # get desired progress value at time
        progress = min(elapsed / time, 1.0)
        # get desires position at time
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

        # simulate a step
        pb.stepSimulation(physicsClientId=instance_id)

        # track robot position
        pos.append(pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)[0])

        # add elapsed time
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

    # return positions the robot was at during its movement
    return pos


# --- class ---
    
# define class for maniging and controlling robot inside simulation
class robot:

    motors = {}

    # define function for setting up robot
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
        # change default properties of robot urdf file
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

        # return robot id
        return robot_id

    # define function for setting up robot
    @staticmethod
    def instruct(*, instance_id, robot_id, dir=[0,0], rot=0):

        # list of all positions after each sim step
        pos = []
        # turn robot
        target_rot = [wheel_dist_circ / wheel_circ * rot] * 3 * turn_slip
        pos.extend(move(robot_id=robot_id, instance_id=instance_id, target_angles=target_rot, max_vel=max_wheel_vel))
        # move robot
        target_dir = [(-math.sin(math.radians(angle)) * dir[0] + math.cos(math.radians(angle)) * dir[1]) * 360 * 1000 * move_slip / wheel_circ for angle in wheel_angle]
        pos.extend(move(robot_id=robot_id, instance_id=instance_id, target_angles=target_dir, max_vel=max_wheel_vel))

        #return positions
        return pos

    # define function for getting ultrasonic sensor data
    @staticmethod
    def sensors(*, instance_id, robot_id):
        # get robot direction and position
        pos, rot = pb.getBasePositionAndOrientation(robot_id, physicsClientId=instance_id)

        # for each angle raycast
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
            # get relative rotation
            ray_pos_centre = pb.multiplyTransforms(
                pos,
                rot,
                [0, 0, sensor_hight_offset],
                pb.getQuaternionFromEuler([0, 0, math.radians(a)]),
                physicsClientId=instance_id
            )[0]
            # get ray starting position
            ray_pos = [ray_pos_centre[i] + ray_dir[i] * sensor_distance_offset for i in range(3)]
            # get ray ending position
            ray_end = [ray_pos[i] + ray_dir[i] * sensor_max_dist for i in range(3)]
            # cast the ray
            r = pb.rayTest(ray_pos, ray_end, physicsClientId=instance_id)[0]
            # get first object ray hit
            hit_obj = r[0]
            # get percent of ray where hit occured
            hit_f = r[2]

            # if out of range set value to max
            if hit_obj == -1:
                hit_f = 1
            # cast value
            values.append(hit_f)

        # return sensor values
        return  values
