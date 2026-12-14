import math

# defines configs used in sim lib

# --- sim ---
# sim gravity in m/s^2
gravity = [0, 0, -9.81]
# time progressed per simulated tick in s 
step_time = 1.0 / 120.0
# camera distance (in m)
camera_dist = 1.5


# --- robot ---
# default location of robot urdf file
default_robot_file = "model_folder/robot/urdf/robot.urdf"
# wheel_angle (in degrees)$
wheel_angle = [210, 330, 90]
# omni wheel radius (in mm)
wheel_rad = 18.5
# distance from robot center to wheel contact surface midpoint in mm
wheel_dist = 114.5
# max wheel rotation velocity in degrees/s
max_wheel_vel = 120
# max torque of motor in (Nm)
wheel_force = 0.0785
# arbituarry value to account for slip while moving
move_slip = 1.4
# arbituarry value to account for slip while turning
turn_slip = 1
# omni wheel circumfrence in mm
wheel_circ = (wheel_rad * 2 * math.pi)
# circumfrance of circle between all wheel contact surface midpoints
wheel_dist_circ = (wheel_dist * 2 * math.pi)

# PD controller configs
# defaults
default_kp = 5.0
default_kd = 0.2
default_angle_buffer = math.radians(1)
default_vel_buffer = 0.001
# overrides of default properties of the robot urdf file
robot_properties = {
                "frame":{ # frame of robot
                    "mass": 0.01,
                    "lateralFriction": 0.6,
                    "restitution": 0.4
                },
                "wheel":{ # 3 wheels
                    "mass": 0.008,
                    "lateralFriction": 0.4,
                    "spinningFriction": 0.1,
                    "rollingFriction": 0.1,
                    "restitution": 0.2,
                    "jointDamping": 0#.0001
                },
                "subwheel":{ # 8x3 wheels on the wheels
                    "mass": 0.002,
                    "lateralFriction": 1,
                    "spinningFriction": 0,
                    "rollingFriction": 0,
                    "restitution": 0.2,
                    "jointDamping": 0
                }
            }
# rotation of ultrasonic sensor in center of robot (in degrees)
sensor_angle = [180, 300, 60]
# horisontal offset of ultrasonic sensor from center of robot in (in m)
sensor_distance_offset = 0.055
# vertical offset of ultrasonic sensor from center of robot (in m)
sensor_hight_offset = 0.0175
# max ultrasonic sensor distance (in m)
sensor_max_dist = 4


# --- maze ---
# tile width and length in m
tile_size = 0.3
# wall width in m (does subtract from space in tile)
wall_thickness = 0.005
# wall_height
wall_height = 0.1
# default seed
default_seed = 0
# default tile row and collum count
default_maze_dimentions = [5, 5]
# default tile the robot spawns on
default_start_tile = [0,0]
# default tile the robot tries to reach
default_end_tile = [default_maze_dimentions[0]-1,default_maze_dimentions[1]-1]