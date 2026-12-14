# --- imports ---

# import basic libraries
import time
import random
import math

# import libraries for file management
import os
import glob

# import physics library
import pybullet as pb

# import library for simulating robot
from sim_lib import sim, robot, maze

# import neuralnetwork library
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


# --- constants ---

# size of randomly generated maze in tiles
maze_dimentions = [5, 5]

# (index starts at 0)
# tile the robot spawns on
start_tile = [0, 0]
# the tile the robot is graded on based on proximity 
end_tile = [4, 4]

# max possible random translation offset from start when spawning (in m)
start_rand_pos_offset = 0.02
# max possible random rotation offset from start when spawning (in degrees)
start_rand_rot_offset = 360

# seed used for maze generation
seed = 12345
# amount of times the network can provide the robot an instruction per neccessary step to complete the maze
steps_per_min_steps = 2
# dimentions of tile (in m)
tile_size = 0.3

# offset from wall that will count as a collision (in m)
wall_buffer = 0.12
# reward for each tile traveled closer to end tile each step (also a penalty if progress is negative)
progress_reward_multiplier = 1.5
# penalty for collision with wall during step
collision_penalty = 0.25
# reward for no longer touching wall at end of step
collision_prevention_reward = 0.5

# amount of previous inputs and outputs fed into network
history_size = 20
# amount of input neurons in network
input_neuron = 3 + history_size * 6
# amount hidden layers of neurons in network
hidden_layers = 2
# amount of neurons in each hidden layer
hidden_neurons = 128

# amount of episodes to train
episodes = 100

# folder location to progress training in
checkpoint_folder = "checkpoints/test_128-128_20-steps_v2" 


# --- function definitions ---

# return the tile a position is on
def get_tile_from_pos(pos):
    x = math.floor(pos[0] / tile_size)
    y = math.floor(pos[1] / tile_size)
    return [x, y]

# determin if any of provided positions are in proximity to a wall
def get_collision(positions):
    # check for each position in list
    for pos in positions:
        # determine position in m relative to the tile its over
        rel_pos = [pos[0]%tile_size, pos[1]%tile_size]
        # determine if the position extends over the detection threshold
        col_check = [
            -1 if rel_pos[0] < wall_buffer else 1 if tile_size - rel_pos[0] < wall_buffer else 0,
            -1 if rel_pos[1] < wall_buffer else 1 if tile_size - rel_pos[1] < wall_buffer else 0
        ]
        # check all potention collisions against their corisponding wall
        collision =  False
        if 0 in col_check:
            collum, row = get_tile_from_pos(pos)
            walls = maze.get_walls(maze=maze_data, row=row, collum=collum)
            match col_check:
                case [1, 0]:
                    if walls["right"]:
                        collision = True
                        break
                case [-1, 0]:
                    if walls["left"]:
                        collision = True
                        break
                case [0, 1]:
                    if walls["up"]:
                        collision = True
                        break
                case [0, -1]:
                    if walls["down"]:
                        collision = True
                        break
        else:
            collision = True
            break
    return collision

# load the latest checkpoint in the currently defined folder
def load_latest(folder):
    files = sorted(glob.glob(f"{folder}/*.pt"))
    if not files:
        return 0
    checkpoint = torch.load(files[-1])
    network.load_state_dict(checkpoint["network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["episode"] + 1

# prompt network for action based on inputs
def get_action(inputs):
    mean = network(inputs)
    std = torch.ones_like(mean) * 0.5
    distribution = Normal(mean, std)
    action = distribution.sample()
    prob = distribution.log_prob(action).sum()
    return action, prob

# get reward value based on performance metrics
def get_reward(step):
    # reward progression towards end
    r = float(step["progress"] * progress_reward_multiplier)
    if step["start_in_collision"] and not step["end_in_collision"]:
        # reward no longer touching wall
        r += collision_prevention_reward
    elif step["collision"]:
        # punish collision
        r -= collision_penalty
        print(r)
    return r

# train network on the calculated reward for each step
def update_policy(steps):
    # get rewards for each step
    rewards = [get_reward(s) for s in steps]
    baseline = sum(rewards) / len(rewards)

    # get distance from desired result
    losses = [-s["probability"] * (r - baseline) for s, r in zip(steps, rewards)]
    loss = torch.stack(losses).sum()

    # update_policy policy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# --- execution ---

# generate structure of network
layers = []
layers.append(nn.Linear(input_neuron, hidden_neurons))
layers.append(nn.ReLU())
for _ in range(hidden_layers - 1):
    layers.append(nn.Linear(hidden_neurons, hidden_neurons))
    layers.append(nn.ReLU())
layers.append(nn.Linear(hidden_neurons, 3))
network = nn.Sequential(*layers)
optimizer = optim.Adam(network.parameters(), lr=2e-3)

# find latest checkpont to continue training
os.makedirs(checkpoint_folder, exist_ok=True)
start_episode = load_latest(checkpoint_folder)

# loop through all specified episodes to simulate
for episode in range(start_episode, start_episode + episodes):
    # setup physics instance
    instance_id = sim.setup(gui=False)
    # spawn robot in instance
    robot_id = robot.setup(
        instance_id=instance_id,
        start_offset=[random.uniform(-1, 1) * start_rand_pos_offset, random.uniform(-1, 1) * start_rand_pos_offset, 0.03],
        start_rot=random.uniform(0, 1) * start_rand_rot_offset,
        start_tile=[0,0]
    )
    # build and solve maze in instance
    maze_data = maze.setup(instance_id=instance_id, seed=seed, rows=maze_dimentions[1], collums=maze_dimentions[0])
    maze_sol = maze.solve(maze=maze_data, start_tile=start_tile, end_tile=end_tile)
    # determine minimum amount of steps to solve the generated maze
    min_sol_steps = sum(c != n for c, n in zip(maze_sol, maze_sol[1:])) +1
    max_steps = math.ceil(min_sol_steps * steps_per_min_steps)

    # create lists for tracking steps and network inputs and outputs
    steps = []
    history = [0] * 6 * history_size

    # itterate through all requested steps
    for step in range(max_steps):
        # get ultrasonic sensor values
        sensor_data = robot.sensors(instance_id=instance_id, robot_id=robot_id)
        # collect inputs to feed to network
        inputs = torch.tensor(sensor_data + history[:(history_size * 6)], dtype=torch.float32)
        # get network output from input values
        raw_action, probability = get_action(inputs)
        # clamp actions between -1 and 1
        action = torch.tanh(raw_action)

        # instruct robot in simulation to execute instructions
        positions = robot.instruct(
            instance_id=instance_id,
            robot_id=robot_id,
            dir=[action[0].item()*tile_size, action[1].item()*tile_size],
            rot=action[2].item()*180
        )

        # determine the tile the robot was on before the instruction
        prev_tile = get_tile_from_pos(positions[0])
        # determine the tile the robot is on after the instruction
        cur_tile = get_tile_from_pos(positions[-1])
        # determine distance to end tile in tiles from position before instruction
        prev_dist = len(maze.solve(maze=maze_data, start_tile=prev_tile, end_tile=end_tile))
        # determine distance to end tile in tiles from position after instructions
        cur_dist = len(maze.solve(maze=maze_data, start_tile=cur_tile, end_tile=end_tile))
        # determine the difference in distance to end tile in tiles
        progress = prev_dist - cur_dist

        # determine if robot collided with wall while executing instruction
        collision = get_collision(positions)
        # determine if robot was touching wall before instruction
        start_in_collision = get_collision([positions[0]])
        # determine if robot was touching wall before instruction
        end_in_collision = get_collision([positions[-1]])

        # store inputs and outputs
        history = action.detach().tolist() + sensor_data + history[:(history_size * 6)]

        steps.append(
            {
                "step": step,
                "action": raw_action.tolist(),
                "probability": probability,
                "progress": progress,
                "collision": collision,
                "start_in_collision": start_in_collision,
                "end_in_collision": end_in_collision

            }
        )

    # shut down physics instance
    pb.disconnect(instance_id)

    # update network
    update_policy(steps)

    # save network perameters to folder
    torch.save({
        "episode": episode,
        "network": network.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, f"{checkpoint_folder}/{episode:04d}.pt")

