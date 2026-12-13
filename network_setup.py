import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

history_size = 10
input_neuron = 3 + history_size * 6

hidden_layers = 3
hidden_neurons = 64

layers = []

layers.append(nn.Linear(input_neuron, hidden_neurons))
layers.append(nn.ReLU())

for _ in range(hidden_layers - 1):
    layers.append(nn.Linear(hidden_neurons, hidden_neurons))
    layers.append(nn.ReLU())

layers.append(nn.Linear(hidden_neurons, 3))

network = nn.Sequential(*layers)

optimizer = optim.Adam(network.parameters(), lr=1e-3)