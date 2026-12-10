import math

import torch
import torch.nn as nn
import numpy as np

from data import make_data
from plots import plot_results

class PINN(nn.Module):
    """Tanh MLP for the GL order parameter ψ(x) with a learnable coherence length ξ"""

    def __init__(self, width=32, depth=3):
        super().__init__()
        layers = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.log_xi = nn.Parameter(torch.tensor(math.log(0.5)))

    def forward(self, x):
        return self.net(x)

    @property
    def xi(self):
        """Coherence length, trained as log ξ so it stays positive"""
        return torch.exp(self.log_xi)


def residual(model, x):
    """GL residual ξ²ψ'' + ψ − ψ³ of the network at points x"""
    x = x.requires_grad_(True)
    psi = model(x)
    dpsi = torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x, torch.ones_like(dpsi), create_graph=True)[0]
    return model.xi**2 * d2psi + psi - psi**3


def loss_fn(model, x_data, psi_data, x_col):
    """Data, physics and ψ(0) = 0 boundary losses, as a total and separately"""
    data = ((model(x_data) - psi_data) ** 2).mean()
    physics = (residual(model, x_col) ** 2).mean()
    boundary = (model(torch.zeros(1, 1)) ** 2).mean()
    return data + physics + boundary, (data, physics, boundary)


def train(model, x_data, psi_data, x_col, steps=5000, lr=1e-3):
    """Train the network and ξ with Adam, recording ξ and the loss parts each step"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"xi": [], "data": [], "physics": [], "boundary": []}
    for step in range(steps):
        opt.zero_grad()
        loss, (data, physics, boundary) = loss_fn(model, x_data, psi_data, x_col)
        loss.backward()
        opt.step()
        history["xi"].append(model.xi.item())
        history["data"].append(data.item())
        history["physics"].append(physics.item())
        history["boundary"].append(boundary.item())
        if step % 500 == 0:
            print(f"{step:5d}  ξ = {model.xi.item():.4f}  loss = {loss.item():.2e}")
    return history


if __name__ == "__main__":
    xi_true = 1.0
    x, psi = make_data(xi=xi_true, n=50, noise=0.03, rng=np.random.default_rng(0))
    x_data = torch.tensor(x, dtype=torch.float32).reshape(-1,1)
    psi_data = torch.tensor(psi, dtype=torch.float32).reshape(-1,1)
    x_col = torch.linspace(0,10,200).reshape(-1,1)
    model = PINN()
    history = train(model, x_data, psi_data, x_col)
    xi = model.xi.item()
    print(f"ξ recovered = {xi:.4f}  (true {xi_true}, error {abs(xi - xi_true) / xi_true * 100:.1f}%)")
    plot_results(model, x, psi, history, xi_true, noise=0.03)
