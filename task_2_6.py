import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import copy
import time

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter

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
    net,
    input_size,
    num_l1,
    output_size,
    lambda_IC,
    lambda_phys,
    col_points,
    num_epochs,
    lr,
)

num_runs = 50  # repeated training runs (timing)

init_state_26 = copy.deepcopy(net.state_dict())
times_26 = []
for run in range(num_runs):
    net.load_state_dict(init_state_26)
    optimizer = optim.Adam(net.parameters(), lr=lr)  # Try with Adam

    # Build the training loop

    # setting up lists for handling loss/accuracy
    losses = []
    losses_phys = []
    losses_data = []
    losses_IC = []

    data_points = len(t)
    t_col = torch.linspace(0, 1, steps=col_points, device=device)

    sync()
    start_time = time.perf_counter()

    for epoch in range(num_epochs):
        # Forward -> Backprob -> Update params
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

        # Data loss (L_d), physics loss (L_phys) and IC loss (L_IC) for all points at once
        loss_data = data_loss(x.squeeze(-1), t, W_1, W_2, b_1, b_2).mean()
        loss_physics = phys_loss(
            t_col.reshape(-1, 1), W_1, W_2, b_1, b_2, mu, m, k
        ).mean()
        loss_IC = IC_loss(W_1, W_2, b_1, b_2)

        # Total PINN loss (L)
        loss = loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

        # loss = criterion(output, x)

        loss.backward()
        optimizer.step()

        losses.append(loss.detach())
        losses_phys.append((lambda_phys * loss_physics).detach())
        losses_data.append(loss_data.detach())
        losses_IC.append((lambda_IC * loss_IC).detach())

        # if epoch % 100 == 0:
        #     print(f"Epoch {epoch+1} : Train Loss {losses[-1].item()}")

    sync()
    time_26 = time.perf_counter() - start_time
    times_26.append(time_26)
print(
    f"Training time (2.6, autograd) over {num_runs} runs: "
    f"{np.mean(times_26):.2f} +/- {np.std(times_26, ddof=1):.2f} s"
)
losses, losses_phys, losses_data, losses_IC = [
    torch.stack(l).cpu().numpy() for l in (losses, losses_phys, losses_data, losses_IC)
]

epoch = np.arange(1, num_epochs + 1)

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
plt.show()

fig.savefig("Plots/task_2_6_losses.pdf", bbox_inches="tight")


# Evaluate on training data
net.eval()
t0 = 0
t_end = 1
t_smooth = np.linspace(t0, t_end, 1000).reshape(-1, 1).astype("float32")
t_smooth_t = torch.from_numpy(t_smooth).to(device)
x_net = net(t_smooth_t)
x_true = closedHarmonicSolution(t_smooth, p)

fig = plt.figure()
plt.plot(t_smooth, x_true, label="True solution")
plt.plot(t_smooth, x_net.detach().cpu().numpy(), label="FNN solution")
plt.legend(fontsize=16)
plt.xlabel("Time", size=16), plt.ylabel("Mass displacement", size=16)
plt.xticks(np.arange(0, 1, 0.1))
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
# plt.show()

fig.savefig("Plots/task_2_6_result.pdf", bbox_inches="tight")
