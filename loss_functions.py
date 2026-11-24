import numpy as np
import torch

""" Analytical functions to calculate the three different loss terms used in the PINN."""


# Data loss (TENSORS)
# y: targets, shape () / (1,) for one point or (N,) for a batch
# x: inputs (time), shape (1,) for one point or (N,1) for a batch
def data_loss(y, x, W1, W2, b1, b2):
    a = W1 * x + b1
    y_net = (W2 * torch.tanh(a)).sum(-1) + b2
    return (y - y_net) ** 2


# IC loss (TENSORS)
def IC_loss(W1, W2, b1, b2):
    NN0 = ((W2 * torch.tanh(b1)).sum() + b2 - 1) ** 2
    sech2 = 1 - torch.tanh(b1) ** 2
    dNNt0 = ((W2 * sech2 * W1).sum()) ** 2

    return NN0 + dNNt0


# physics loss (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def phys_loss(x, W1, W2, b1, b2, mu, m, k):
    a = W1 * x + b1
    th = torch.tanh(a)
    sech2 = 1 - th**2
    dNNtt = (W2 * (-2 * th * sech2) * W1**2).sum(-1)
    dNNt = (W2 * sech2 * W1).sum(-1)
    NN = (W2 * th).sum(-1) + b2

    return (dNNtt + mu / m * dNNt + k / m * NN) ** 2


# Data loss modified (TENSORS)
# y: targets, shape () / (1,) for one point or (N,) for a batch
# x: inputs (time), shape (1,) for one point or (N,1) for a batch
def data_loss_mod(y, x, W1, W2, b1, b2):
    a = W1 * x + b1
    y_net = (W2 * torch.tanh(a)).sum(-1) + b2
    y_net_tilde = 1 + x**2 * y_net
    return (y - y_net_tilde) ** 2


# physics loss modified (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def phys_loss_mod(x, W1, W2, b1, b2, mu, m, k):
    a = W1 * x + b1
    y_net = (W2 * torch.tanh(a)).sum(-1) + b2
    y_tilde = 1 + x**2 * y_net
    dNNt = torch.autograd.grad(
        y_tilde,
        x,
        grad_outputs=torch.ones_like(y_tilde),
        create_graph=True,
    )[0]
    dNNtt = torch.autograd.grad(
        dNNt,
        x,
        grad_outputs=torch.ones_like(dNNt),
        create_graph=True,
    )[0]
    return (dNNtt + mu / m * dNNt + k / m * y_tilde) ** 2


# Vectorised versions of data_loss_mod / phys_loss_mod (all points in one call, for MPS).
# data: y (N,) targets, x (N,1) times -> per-point squared errors (N,)
def data_loss_mod_vec(y, x, W1, W2, b1, b2):
    y_net = (W2 * torch.tanh(W1 * x + b1)).sum(-1) + b2
    y_net_tilde = 1 + x.squeeze(-1) ** 2 * y_net
    return (y - y_net_tilde) ** 2


# physics: x (C,1) collocation times with requires_grad=True -> per-point squared residuals (C,)
# Each point only depends on its own time, so grad of the SUM gives the per-point derivative.
def phys_loss_mod_vec(x, W1, W2, b1, b2, mu, m, k):
    y_net = (W2 * torch.tanh(W1 * x + b1)).sum(-1) + b2
    y_tilde = 1 + x.squeeze(-1) ** 2 * y_net
    dNNt = torch.autograd.grad(y_tilde.sum(), x, create_graph=True)[0]
    dNNtt = torch.autograd.grad(dNNt.sum(), x, create_graph=True)[0]
    return (dNNtt.squeeze(-1) + mu / m * dNNt.squeeze(-1) + k / m * y_tilde) ** 2


# Data loss modified (TENSORS)
# y: targets, shape () / (1,) for one point or (N,) for a batch
# x: inputs (time, space), shape (1,) for one point or (N,1) for a batch
def data_loss_mod_3(y_tilde, y, p):
    L, alpha = p
    return (y - y_tilde) ** 2


# physics loss modified (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def phys_loss_mod_3(y_tilde, x, p):
    L, alpha = p
    y_tilde
    dNNx = torch.autograd.grad(
        y_tilde,
        x[:, 0],
        grad_outputs=torch.ones_like(dNNt),
        create_graph=True,
    )[0]
    dNNxx = torch.autograd.grad(
        dNNx,
        x[:, 0],
        grad_outputs=torch.ones_like(dNNt),
        create_graph=True,
    )[0]
    dNNt = torch.autograd.grad(
        y_tilde,
        x[:, 1],
        grad_outputs=torch.ones_like(y_tilde),
        create_graph=True,
    )[0]
    return (dNNt - alpha * dNNxx) ** 2


# physics loss modified (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def IC_loss_mod_3(y_tilde, x, p):
    L, alpha = p
    idx = np.where(x[:, 1] == 0)  # Finding the initial conditions where t = 0
    y_tilde0 = y_tilde[idx]
    x0 = x[idx, :]
    return (y_tilde0 - torch.sin(torch.pi * x0 / L)) ** 2
