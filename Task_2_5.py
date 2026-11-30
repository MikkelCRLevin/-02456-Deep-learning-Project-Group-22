import copy
import time

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from lossderivatives_vec import grads_data, grads_phys, grads_ic

torch.manual_seed(0)

# Import training data from Task 2.1
from Task_2_1 import t, x, p, closedHarmonicSolution, mu, k, m

# Import loss functions
from loss_functions import data_loss, IC_loss, phys_loss

# Device (Metal/MPS or CPU) is chosen in net.py
from net import device, sync

x = x.reshape(-1, 1).astype("float32")
t = t.reshape(-1, 1).astype("float32")
x = torch.from_numpy(x).to(device)
t = torch.from_numpy(t).to(device)

""" Define simple NN and hyper parameters """
from net import (
    net as net,
    net_weak as net_weak,
    input_size,
    num_l1,
    output_size,
    lambda_IC,
    lambda_phys,
    col_points,
    num_epochs,
    lr,
)

P = [m, mu, k]

t_col = torch.linspace(0, 1, steps=col_points, device=device)
data_points = len(t)

# Build the training loop (WEAK)
# setting up lists for handling loss/accuracy
losses_weak = []
losses_phys_weak = []
losses_data_weak = []
losses_IC_weak = []

num_runs = 50  # repeated training runs (timing)

init_state_weak = copy.deepcopy(net_weak.state_dict())
times_weak = []
for run in range(num_runs):
    net_weak.load_state_dict(init_state_weak)
    losses_weak, losses_phys_weak, losses_data_weak, losses_IC_weak = [], [], [], []
    optimizer_weak = optim.Adam(net_weak.parameters(), lr=lr)  # Try with Adam

    sync()
    start_weak = time.perf_counter()

    for epoch in range(num_epochs):
        # Forward -> Backprob (manual) -> Update params
        ## Train
        loss = 0
        net_weak.train()
        optimizer_weak.zero_grad()

        output = net_weak(t)
        param_list = list(net_weak.parameters())

        # Should fit the list from the NN
        W_1 = param_list[0].flatten()
        b_1 = param_list[1].flatten()
        W_2 = param_list[2].flatten()
        b_2 = param_list[3].flatten()

        # Check that the sizes are correct
        assert len(W_1) == num_l1
        assert len(W_2) == num_l1
        assert len(b_1) == num_l1
        assert len(b_2) == output_size

        # Data loss (L_d) and its gradients for all points at once
        loss_data = data_loss(x.squeeze(-1), t, W_1, W_2, b_1, b_2).mean()
        gradDataW1, gradDataW2, gradDatab1, gradDatab2 = grads_data(
            t, x.squeeze(-1), W_1, W_2, b_1, b_2
        )

        # Physics loss (L_phys) and its gradients for all points at once
        loss_physics = phys_loss(
            t_col.reshape(-1, 1), W_1, W_2, b_1, b_2, mu, m, k
        ).mean()
        gradPhysW1, gradPhysW2, gradPhysb1, gradPhysb2 = grads_phys(
            t_col.reshape(-1, 1), W_1, W_2, b_1, b_2, m, mu, k
        )

        # Boundary/IC loss (L_IC) and its gradients
        loss_IC = IC_loss(W_1, W_2, b_1, b_2)
        gradICW1, gradICW2, gradICb1, gradICb2 = grads_ic(W_1, W_2, b_1, b_2)

        # Total PINN loss (L)
        loss = loss_data + loss_IC + loss_physics

        # Total gradient loss W1
        gradW1 = gradDataW1 + gradPhysW1 + gradICW1

        # Total gradient loss W2
        gradW2 = gradDataW2 + gradPhysW2 + gradICW2

        # Total gradient loss b1
        gradb1 = gradDatab1 + gradPhysb1 + gradICb1

        # Total gradient loss b2
        gradb2 = gradDatab2 + gradPhysb2 + gradICb2

        # adding the gradients computed to the weights
        for name, parameter in net_weak.named_parameters():
            if name == "W_1":
                parameter.grad = gradW1.detach().reshape((num_l1, 1))
            elif name == "W_2":
                parameter.grad = gradW2.detach().reshape((1, num_l1))
            elif name == "b_1":
                parameter.grad = gradb1.detach()
            elif name == "b_2":
                parameter.grad = gradb2.detach()
            else:
                print("fail....")

        optimizer_weak.step()

        losses_weak.append(loss.detach())
        losses_phys_weak.append(loss_physics.detach())
        losses_data_weak.append(loss_data.detach())
        losses_IC_weak.append(loss_IC.detach())

        # if epoch % 100 == 0:
        #     print(f"Epoch {epoch+1} : Train Loss {losses_weak[-1].item()}")

    sync()
    time_weak = time.perf_counter() - start_weak
    times_weak.append(time_weak)
print(
    f"Training time (weak) over {num_runs} runs: "
    f"{np.mean(times_weak):.2f} +/- {np.std(times_weak, ddof=1):.2f} s"
)
losses_weak, losses_phys_weak, losses_data_weak, losses_IC_weak = [
    torch.stack(l).cpu().numpy()
    for l in (losses_weak, losses_phys_weak, losses_data_weak, losses_IC_weak)
]

# Build the training loop (STRONG)
# setting up lists for handling loss/accuracy
losses = []
losses_phys = []
losses_data = []
losses_IC = []

init_state_strong = copy.deepcopy(net.state_dict())
times_strong = []
for run in range(num_runs):
    net.load_state_dict(init_state_strong)
    losses, losses_phys, losses_data, losses_IC = [], [], [], []
    optimizer = optim.Adam(net.parameters(), lr=lr)  # Try with Adam

    sync()
    start_strong = time.perf_counter()

    for epoch in range(num_epochs):
        # Forward -> Backprob (manual) -> Update params
        ## Train
        loss = 0
        net.train()
        optimizer.zero_grad()

        output = net(t)
        param_list = list(net.parameters())

        # Should fit the list from the NN
        W_1 = param_list[0].flatten()
        b_1 = param_list[1].flatten()
        W_2 = param_list[2].flatten()
        b_2 = param_list[3].flatten()

        # Check that the sizes are correct
        assert len(W_1) == num_l1
        assert len(W_2) == num_l1
        assert len(b_1) == num_l1
        assert len(b_2) == output_size

        # Data loss (L_d), physics loss (L_phys) and their gradients for all points at once
        loss_data = data_loss(x.squeeze(-1), t, W_1, W_2, b_1, b_2).mean()
        loss_physics = phys_loss(
            t_col.reshape(-1, 1), W_1, W_2, b_1, b_2, mu, m, k
        ).mean()
        gradDataW1, gradDataW2, gradDatab1, gradDatab2 = grads_data(
            t, x.squeeze(-1), W_1, W_2, b_1, b_2
        )
        gradPhysW1, gradPhysW2, gradPhysb1, gradPhysb2 = grads_phys(
            t_col.reshape(-1, 1), W_1, W_2, b_1, b_2, m, mu, k
        )

        # Boundary/IC loss (L_IC) and its gradients
        loss_IC = IC_loss(W_1, W_2, b_1, b_2)
        gradICW1, gradICW2, gradICb1, gradICb2 = grads_ic(W_1, W_2, b_1, b_2)

        # Total PINN loss (L)
        loss = loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

        # Total gradient loss W1
        gradW1 = gradDataW1 + lambda_phys * gradPhysW1 + lambda_IC * gradICW1

        # Total gradient loss W2
        gradW2 = gradDataW2 + lambda_phys * gradPhysW2 + lambda_IC * gradICW2

        # Total gradient loss b1
        gradb1 = gradDatab1 + lambda_phys * gradPhysb1 + lambda_IC * gradICb1

        # Total gradient loss b2
        gradb2 = gradDatab2 + lambda_phys * gradPhysb2 + lambda_IC * gradICb2

        # adding the gradients computed to the weights
        for name, parameter in net.named_parameters():
            if name == "W_1":
                parameter.grad = gradW1.detach().reshape((num_l1, 1))
            elif name == "W_2":
                parameter.grad = gradW2.detach().reshape((1, num_l1))
            elif name == "b_1":
                parameter.grad = gradb1.detach()
            elif name == "b_2":
                parameter.grad = gradb2.detach()
            else:
                print("fail....")

        optimizer.step()

        losses.append(loss.detach())
        losses_phys.append((lambda_phys * loss_physics).detach())
        losses_data.append(loss_data.detach())
        losses_IC.append((lambda_IC * loss_IC).detach())

        # if epoch % 100 == 0:
        #     print(f"Epoch {epoch+1} : Train Loss {losses[-1].item()}")

    sync()
    time_strong = time.perf_counter() - start_strong
    times_strong.append(time_strong)
print(
    f"Training time (strong) over {num_runs} runs: "
    f"{np.mean(times_strong):.2f} +/- {np.std(times_strong, ddof=1):.2f} s"
)
losses, losses_phys, losses_data, losses_IC = [
    torch.stack(l).cpu().numpy() for l in (losses, losses_phys, losses_data, losses_IC)
]


epoch = np.arange(1, num_epochs + 1)

fig = plt.figure()
plt.plot(epoch, losses_weak, "b", label="total")
plt.plot(epoch, losses_phys_weak, label="physics")
plt.plot(epoch, losses_data_weak, label="data")
plt.plot(epoch, losses_IC_weak, label="IC")
plt.legend(fontsize=16)
plt.xlabel("Updates", size=16), plt.ylabel("Loss", size=16)
plt.semilogy()
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
# plt.show()
fig.savefig("Plots/task_2_5_losses_weak.pdf", bbox_inches="tight")

fig = plt.figure()
plt.plot(epoch, losses, "b", label="total")
plt.plot(epoch, losses_phys, label="physics")
plt.plot(epoch, losses_data, label="data")
plt.plot(epoch, losses_IC, label="IC")
plt.legend(fontsize=16)
plt.xlabel("Updates", size=16), plt.ylabel("Loss", size=16)
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
# plt.show()
fig.savefig("Plots/task_2_5_losses.pdf", bbox_inches="tight")

# Evaluate on training data
net.eval()
t0 = 0
t_end = 1
t_smooth = np.linspace(t0, t_end, 1000).reshape(-1, 1).astype("float32")
t_smooth_t = torch.from_numpy(t_smooth).to(device)
x_net = net(t_smooth_t)
x_net_weak = net_weak(t_smooth_t)
x_true = closedHarmonicSolution(t_smooth, p)

fig = plt.figure()
plt.plot(t_smooth, x_true, label="True solution")
plt.plot(t_smooth, x_net.detach().cpu().numpy(), label="FNN solution")
plt.plot(
    t_smooth,
    x_net_weak.detach().cpu().numpy(),
    linestyle="dashed",
    label="FNN solution (weak)",
)
plt.legend()
plt.xlabel("Time", size=16), plt.ylabel("Mass displacement", size=16)
plt.xticks(np.arange(0, 1, 0.1))
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
# plt.show()
fig.savefig("Plots/task_2_5_result.pdf", bbox_inches="tight")
