# This code is a striped down copy of the single threaded training program simply with the reward calculation and model feedback removed.
# for exlpanitory comments please refer to training.py
import pybullet as pb
import time
import random
import math

import os
import glob

from sim_lib import sim, robot, maze

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

maze_dimentions = [5, 5]
start_tile = [0, 0]
end_tile = [4, 4]

start_rand_pos_offset = 0.02
start_rand_rot_offset = 360

seed = 12345
steps_per_min_steps = 4
tile_size = 0.3

wall_buffer = 0.12

history_size = 20
input_neuron = 3 + history_size * 6

hidden_layers = 2
hidden_neurons = 128

checkpoint_folder = "checkpoints/test_rand-seed_128-128_10per20-step" 



def load_latest(folder):
    files = sorted(glob.glob(f"{folder}/*.pt"))
    if not files:
        return 0
    checkpoint = torch.load(files[-1])
    network.load_state_dict(checkpoint["network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["episode"] + 1

def get_action(inputs):
    mean = network(inputs)
    std = torch.ones_like(mean) * 0.5
    distribution = Normal(mean, std)
    action = distribution.sample()
    prob = distribution.log_prob(action).sum()
    return action, prob

layers = []

layers.append(nn.Linear(input_neuron, hidden_neurons))
layers.append(nn.ReLU())
for _ in range(hidden_layers - 1):
    layers.append(nn.Linear(hidden_neurons, hidden_neurons))
    layers.append(nn.ReLU())
layers.append(nn.Linear(hidden_neurons, 3))

network = nn.Sequential(*layers)
optimizer = optim.Adam(network.parameters(), lr=1e-3)

start_episode = load_latest(checkpoint_folder)


instance_id = sim.setup(gui=True)

robot_id = robot.setup(
    instance_id=instance_id,
    start_offset=[random.uniform(-1, 1) * start_rand_pos_offset, random.uniform(-1, 1) * start_rand_pos_offset, 0.03],
    start_rot=random.uniform(0, 1) * start_rand_rot_offset,
    start_tile=[0,0]
)

maze_data = maze.setup(instance_id=instance_id, seed=seed, rows=maze_dimentions[1], collums=maze_dimentions[0])
maze_sol = maze.solve(maze=maze_data, start_tile=start_tile, end_tile=end_tile)

min_sol_steps = sum(c != n for c, n in zip(maze_sol, maze_sol[1:])) +1

max_steps = math.ceil(min_sol_steps * steps_per_min_steps)

steps = []
history = [0] * 6 * history_size

for step in range(max_steps):
    sensor_data = robot.sensors(instance_id=instance_id, robot_id=robot_id)

    inputs = torch.tensor(sensor_data + history[:(history_size * 6)], dtype=torch.float32)
    raw_action, probability = get_action(inputs)
    action = torch.tanh(raw_action)

    positions = robot.instruct(
        instance_id=instance_id,
        robot_id=robot_id,
        dir=[action[0].item()*tile_size, action[1].item()*tile_size],
        rot=action[2].item()*180
    )

    history = action.detach().tolist() + sensor_data + history[:(history_size * 6)]

pb.disconnect(instance_id)

