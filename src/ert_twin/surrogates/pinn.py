
import torch
import torch.nn as nn


class ERT_PINN(nn.Module):
    """
    Fully connected neural network for 2.5D ERT potential prediction.
    """

    def __init__(
        self,
        input_dim=5,
        hidden_dim=64,
        num_hidden_layers=4,
        output_dim=1
    ):
        super().__init__()

        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
