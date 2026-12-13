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
steps_per_min_steps = 2
tile_size = 0.3

wall_buffer = 0.12

progress_reward_multiplier = 1
collision_penalty = 0.75
collision_prevention_reward = 0.5

history_size = 10
input_neuron = 3 + history_size * 6

hidden_layers = 3
hidden_neurons = 64

checkpoint_folder = "test" 

def get_action(inputs):

    mean = network(inputs)

    std = torch.ones_like(mean) * 0.5

    distribution = Normal(mean, std)

    action = distribution.sample()

    prob = distribution.log_prob(action).sum()

    return action, prob

def get_tile_from_pos(pos):
    x = math.floor(pos[0] / tile_size)
    y = math.floor(pos[1] / tile_size)

    return [x, y]

def get_collision(positions):
    for pos in positions:
        
        rel_pos = [pos[0]%tile_size, pos[1]%tile_size]
        col_check = [
            -1 if rel_pos[0] < wall_buffer else 1 if tile_size - rel_pos[0] < wall_buffer else 0,
            -1 if rel_pos[1] < wall_buffer else 1 if tile_size - rel_pos[1] < wall_buffer else 0
        ]
        collision =  False
        if 0 in col_check:
            collum, row = get_tile_from_pos(pos)
            walls = maze.get_walls(maze=maze_data, row=row, collum=collum)
            match col_check:
                case [1, 0]:
                    if walls["up"]:
                        collision = True
                        break
                case [-1, 0]:
                    if walls["down"]:
                        collision = True
                        break
                case [0, 1]:
                    if walls["right"]:
                        collision = True
                        break
                case [0, -1]:
                    if walls["left"]:
                        collision = True
                        break
        else:
            collision = True
            break
    return collision

def get_reward(step):
    r = float(step["progress"] * progress_reward_multiplier)
    if step["start_in_collision"] and not step["end_in_collision"]:
        r += collision_prevention_reward
    elif step["collision"]:
        r -= collision_penalty
    return r

def update_policy(steps):
    rewards = [get_reward(s) for s in steps]
    baseline = sum(rewards) / len(rewards)

    losses = [-s["probability"] * (r - baseline) for s, r in zip(steps, rewards)]
    loss = torch.stack(losses).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def load_latest(folder):
    files = sorted(glob.glob(f"{folder}/*.pt"))
    if not files:
        return 0
    checkpoint = torch.load(files[-1])
    network.load_state_dict(checkpoint["network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    print(f"resumed from {files[-1]}")
    return checkpoint["episode"] + 1

layers = []

layers.append(nn.Linear(input_neuron, hidden_neurons))
layers.append(nn.ReLU())
for _ in range(hidden_layers - 1):
    layers.append(nn.Linear(hidden_neurons, hidden_neurons))
    layers.append(nn.ReLU())
layers.append(nn.Linear(hidden_neurons, 3))

network = nn.Sequential(*layers)
optimizer = optim.Adam(network.parameters(), lr=1e-3)

os.makedirs(checkpoint_folder, exist_ok=True)
start_episode = load_latest(checkpoint_folder)

for episode in range(start_episode, start_episode + 10):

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

        print(sensor_data + history[:(history_size * 6)])

        inputs = torch.tensor(sensor_data + history[:(history_size * 6)], dtype=torch.float32)
        action, probability = get_action(inputs)

        positions = robot.instruct(
            instance_id=instance_id,
            robot_id=robot_id,
            dir=[action[0].item()*tile_size, action[1].item()*tile_size],
            rot=action[2].item()*180)
        
        prev_tile = get_tile_from_pos(positions[0])
        cur_tile = get_tile_from_pos(positions[-1])

        prev_dist = len(maze.solve(maze=maze_data, start_tile=prev_tile, end_tile=end_tile))
        cur_dist = len(maze.solve(maze=maze_data, start_tile=cur_tile, end_tile=end_tile))

        progress = prev_dist - cur_dist

        collision = get_collision(positions)
        start_in_collision = get_collision([positions[0]])
        end_in_collision = get_collision([positions[-1]])

        history = action.detach().tolist() + sensor_data + history[:(history_size * 6)]
        print(history)

        steps.append(
            {
                "step": step,
                "sensors": sensor_data,
                "action": action.detach(),
                "probability": probability,
                "progress": progress,
                "collision": collision,
                "start_in_collision": start_in_collision,
                "end_in_collision": end_in_collision

            }
        )

    print(steps)

    pb.disconnect(instance_id)

    update_policy(steps)

    torch.save({
        "episode": episode,
        "network": network.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, f"{checkpoint_folder}/{episode:04d}.pt")

