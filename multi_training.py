import pybullet as pb
import time
import random
import math

import os
import glob
import multiprocessing as mp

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

wall_buffer = 0.11

progress_reward_multiplier = 1.5
collision_penalty = 0.25
collision_prevention_reward = 0.5

history_size = 20
input_neuron = 3 + history_size * 6

hidden_layers = 2
hidden_neurons = 128

checkpoint_folder = "checkpoints/test_128-128_20-steps_v2"

num_workers = max(1, (os.cpu_count() or 2) - 7)
episodes_per_update = num_workers
num_updates = 100000
show_gui = False

def get_tile_from_pos(pos):
    x = math.floor(pos[0] / tile_size)
    y = math.floor(pos[1] / tile_size)

    return [x, y]

def get_collision(maze_data, positions):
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

def build_network():
    layers = [nn.Linear(input_neuron, hidden_neurons), nn.ReLU()]
    for _ in range(hidden_layers - 1):
        layers += [nn.Linear(hidden_neurons, hidden_neurons), nn.ReLU()]
    layers.append(nn.Linear(hidden_neurons, 3))
    return nn.Sequential(*layers)

def get_distribution(network, inputs):
    mean = network(inputs)
    return Normal(mean, torch.ones_like(mean) * 0.5)

def get_reward(step):
    r = float(step["progress"] * progress_reward_multiplier)
    if step["start_in_collision"] and not step["end_in_collision"]:
        r += collision_prevention_reward
    elif step["collision"]:
        r -= collision_penalty
    return r

def update_policy(network, optimizer, steps):
    inputs = torch.tensor([s["inputs"] for s in steps], dtype=torch.float32)
    actions = torch.tensor([s["action"] for s in steps], dtype=torch.float32)
    rewards = torch.tensor([get_reward(s) for s in steps], dtype=torch.float32)

    probs = get_distribution(network, inputs).log_prob(actions).sum(dim=1)
    loss = -(probs * (rewards - rewards.mean())).sum() / episodes_per_update

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return rewards.mean().item()

def load_latest(network, optimizer, folder):
    files = sorted(glob.glob(f"{folder}/*.pt"), key=lambda f: int(os.path.splitext(os.path.basename(f))[0]))
    if not files:
        return 0
    checkpoint = torch.load(files[-1])
    network.load_state_dict(checkpoint["network"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["episode"] + 1

def run_episode(job):
    weights, episode_seed, gui = job

    torch.set_num_threads(1)
    torch.manual_seed(episode_seed)
    rng = random.Random(episode_seed)

    network = build_network()
    network.load_state_dict(weights)

    instance_id = sim.setup(gui=gui)

    robot_id = robot.setup(
        instance_id=instance_id,
        start_offset=[rng.uniform(-1, 1) * start_rand_pos_offset, rng.uniform(-1, 1) * start_rand_pos_offset, 0.03],
        start_rot=rng.uniform(0, 1) * start_rand_rot_offset,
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

        inputs = sensor_data + history[:(history_size * 6)]
        with torch.no_grad():
            raw_action = get_distribution(network, torch.tensor(inputs, dtype=torch.float32)).sample()

        action = torch.tanh(raw_action)

        positions = robot.instruct(
            instance_id=instance_id,
            robot_id=robot_id,
            dir=[action[0].item()*tile_size, action[1].item()*tile_size],
            rot=action[2].item()*180
        )
        
        prev_tile = get_tile_from_pos(positions[0])
        cur_tile = get_tile_from_pos(positions[-1])

        prev_dist = len(maze.solve(maze=maze_data, start_tile=prev_tile, end_tile=end_tile))
        cur_dist = len(maze.solve(maze=maze_data, start_tile=cur_tile, end_tile=end_tile))

        progress = prev_dist - cur_dist

        collision = get_collision(maze_data, positions)
        start_in_collision = get_collision(maze_data, [positions[0]])
        end_in_collision = get_collision(maze_data, [positions[-1]])

        history = action.tolist() + sensor_data + history[:(history_size * 6)]
        steps.append(
            {
                "inputs": inputs,
                "action": raw_action.tolist(),
                "progress": progress,
                "collision": collision,
                "start_in_collision": start_in_collision,
                "end_in_collision": end_in_collision
            }
        )

    pb.disconnect(instance_id)

    return steps

def main():
    network = build_network()
    optimizer = optim.Adam(network.parameters(), lr=2e-3)

    os.makedirs(checkpoint_folder, exist_ok=True)
    start = load_latest(network, optimizer, checkpoint_folder)

    with mp.get_context("spawn").Pool(num_workers) as pool:
        for update in range(start, start + num_updates):
            began = time.time()
            weights = network.state_dict()
            jobs = [
                (weights, seed + update * episodes_per_update + i, show_gui and i == 0)
                for i in range(episodes_per_update)
            ]
            steps = [step for episode in pool.map(run_episode, jobs) for step in episode]

            mean_reward = update_policy(network, optimizer, steps)
            print(f"update {update}: {len(steps)} steps, mean reward {mean_reward:.3f}, {time.time() - began:.1f}s")

            torch.save({
                "episode": update,
                "network": network.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, f"{checkpoint_folder}/{update:04d}.pt")

if __name__ == "__main__":
    main()