import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter
from lossderivatives import (
    dL_datadW1,
    dL_PhysdW1,
    dL_ICdW1,
    dL_datadb1,
    dL_Physdb1,
    dL_ICdb1,
    dL_datadW2,
    dL_PhysdW2,
    dL_ICdW2,
    dL_datadb2,
    dL_Physdb2,
    dL_ICdb2,
)

torch.manual_seed(0)

# Import training data from Task 2.1
from Task_2_1 import t, x, p, closedHarmonicSolution, mu, k, m

# Import loss functions
from loss_functions import data_loss, IC_loss, phys_loss

x = x.reshape(-1, 1).astype("float32")
t = t.reshape(-1, 1).astype("float32")
x = torch.from_numpy(x)
t = torch.from_numpy(t)

""" Define simple NN and hyper parameters """
from net import net as net, net_weak as net_weak, input_size, num_l1, output_size, lambda_IC, lambda_phys, col_points, num_epochs, lr

P = [m, mu, k]

t_col = torch.linspace(0, 1, steps=col_points)
data_points = len(t)

# Build the training loop (WEAK)
# setting up lists for handling loss/accuracy
losses_weak = []
losses_phys_weak = []
losses_data_weak = []
losses_IC_weak = []

optimizer_weak = optim.Adam(net_weak.parameters(), lr=lr)  # Try with Adam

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

    # compute gradients given loss
    loss_data_array = torch.zeros(data_points)
    gradDataW1 = torch.zeros(num_l1)
    gradDataW2 = torch.zeros(num_l1)
    gradDatab1 = torch.zeros(num_l1)
    gradDatab2 = torch.zeros(output_size)

    loss_physics_array = torch.zeros(col_points)
    gradPhysW1 = torch.zeros(num_l1)
    gradPhysW2 = torch.zeros(num_l1)
    gradPhysb1 = torch.zeros(num_l1)
    gradPhysb2 = torch.zeros(output_size)

    for i in range(data_points):
        # Data loss (L_d)
        loss_data_array[i] = data_loss(x[i], t[i], W_1, W_2, b_1, b_2)

        # gradient Data loss W1
        gradDataW1 += dL_datadW1(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss W2
        gradDataW2 += dL_datadW2(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss b1
        gradDatab1 += dL_datadb1(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss b2
        gradDatab2 += dL_datadb2(t[i], x[i], W_1, W_2, b_1, b_2)

    for j in range(col_points):
        # Physics loss (no collocation points used yet. Only calculated in data points)
        loss_physics_array[j] = phys_loss(t_col[j], W_1, W_2, b_1, b_2, mu, m, k)

        # gradient Physics loss W1
        gradPhysW1 += dL_PhysdW1(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysW2 += dL_PhysdW2(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysb1 += dL_Physdb1(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysb2 += dL_Physdb2(t_col[j], W_1, W_2, b_1, b_2, P)

    # Boundary/IC loss (L_IC)
    loss_IC = IC_loss(W_1, W_2, b_1, b_2)
    loss_data = torch.sum(loss_data_array) / data_points
    loss_physics = torch.sum(loss_physics_array) / col_points

    # gradient Boundary/IC loss W1
    gradICW1 = dL_ICdW1(W_1, W_2, b_1)

    # gradient Boundary/IC loss W2
    gradICW2 = dL_ICdW2(W_1, W_2, b_1, b_2)

    # gradient Boundary/IC loss b1
    gradICb1 = dL_ICdb1(W_1, W_2, b_1, b_2)

    # gradient Boundary/IC loss b2
    gradICb2 = dL_ICdb2(W_2, b_1, b_2)

    # Total PINN loss (L)
    loss = loss_data + loss_IC + loss_physics

    # Total gradient loss W1
    gradW1 = (
        gradDataW1 / data_points
        + gradPhysW1 / col_points
        + gradICW1
    )

    # Total gradient loss W2
    gradW2 = (
        gradDataW2 / data_points
        + gradPhysW2 / col_points
        + gradICW2
    )

    # Total gradient loss b1
    gradb1 = (
        gradDatab1 / data_points
        + gradPhysb1 / col_points
        + gradICb1
    )

    # Total gradient loss b2
    gradb2 = (
        gradDatab2 / data_points
        + gradPhysb2 / col_points
        + gradICb2
    )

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

    losses_weak.append(loss.data.numpy())
    losses_phys_weak.append(loss_physics.data.numpy())
    losses_data_weak.append(loss_data.data.numpy())
    losses_IC_weak.append(loss_IC.data.numpy())

    if epoch % 100 == 0:
        print(f"Epoch {epoch+1} : Train Loss {losses_weak[-1]}")

# Build the training loop (STRONG)
# setting up lists for handling loss/accuracy
losses = []
losses_phys = []
losses_data = []
losses_IC = []

optimizer = optim.Adam(net.parameters(), lr=lr)  # Try with Adam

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

    # compute gradients given loss
    loss_data_array = torch.zeros(data_points)
    gradDataW1 = torch.zeros(num_l1)
    gradDataW2 = torch.zeros(num_l1)
    gradDatab1 = torch.zeros(num_l1)
    gradDatab2 = torch.zeros(output_size)

    loss_physics_array = torch.zeros(col_points)
    gradPhysW1 = torch.zeros(num_l1)
    gradPhysW2 = torch.zeros(num_l1)
    gradPhysb1 = torch.zeros(num_l1)
    gradPhysb2 = torch.zeros(output_size)

    for i in range(data_points):
        # Data loss (L_d)
        loss_data_array[i] = data_loss(x[i], t[i], W_1, W_2, b_1, b_2)

        # gradient Data loss W1
        gradDataW1 += dL_datadW1(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss W2
        gradDataW2 += dL_datadW2(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss b1
        gradDatab1 += dL_datadb1(t[i], x[i], W_1, W_2, b_1, b_2)

        # gradient Data loss b2
        gradDatab2 += dL_datadb2(t[i], x[i], W_1, W_2, b_1, b_2)

    for j in range(col_points):
        # Physics loss (no collocation points used yet. Only calculated in data points)
        loss_physics_array[j] = phys_loss(t_col[j], W_1, W_2, b_1, b_2, mu, m, k)

        # gradient Physics loss W1
        gradPhysW1 += dL_PhysdW1(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysW2 += dL_PhysdW2(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysb1 += dL_Physdb1(t_col[j], W_1, W_2, b_1, b_2, P)

        # gradient Physics loss W1
        gradPhysb2 += dL_Physdb2(t_col[j], W_1, W_2, b_1, b_2, P)

    # Boundary/IC loss (L_IC)
    loss_IC = IC_loss(W_1, W_2, b_1, b_2)
    loss_data = torch.sum(loss_data_array) / data_points
    loss_physics = torch.sum(loss_physics_array) / col_points

    # gradient Boundary/IC loss W1
    gradICW1 = dL_ICdW1(W_1, W_2, b_1)

    # gradient Boundary/IC loss W2
    gradICW2 = dL_ICdW2(W_1, W_2, b_1, b_2)

    # gradient Boundary/IC loss b1
    gradICb1 = dL_ICdb1(W_1, W_2, b_1, b_2)

    # gradient Boundary/IC loss b2
    gradICb2 = dL_ICdb2(W_2, b_1, b_2)

    # Total PINN loss (L)
    loss = loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

    # Total gradient loss W1
    gradW1 = (
        gradDataW1 / data_points
        + lambda_phys * gradPhysW1 / col_points
        + lambda_IC * gradICW1
    )

    # Total gradient loss W2
    gradW2 = (
        gradDataW2 / data_points
        + lambda_phys * gradPhysW2 / col_points
        + lambda_IC * gradICW2
    )

    # Total gradient loss b1
    gradb1 = (
        gradDatab1 / data_points
        + lambda_phys * gradPhysb1 / col_points
        + lambda_IC * gradICb1
    )

    # Total gradient loss b2
    gradb2 = (
        gradDatab2 / data_points
        + lambda_phys * gradPhysb2 / col_points
        + lambda_IC * gradICb2
    )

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

    losses.append(loss.data.numpy())
    losses_phys.append(lambda_phys * loss_physics.data.numpy())
    losses_data.append(loss_data.data.numpy())
    losses_IC.append(lambda_IC * loss_IC.data.numpy())

    if epoch % 100 == 0:
        print(f"Epoch {epoch+1} : Train Loss {losses[-1]}")


epoch = np.arange(1, num_epochs + 1)

fig = plt.figure()
plt.plot(epoch, losses, "b", label="total")
plt.plot(epoch, losses_phys, label="physics")
plt.plot(epoch, losses_data, label="data")
plt.plot(epoch, losses_IC, label="IC")
plt.plot(epoch, losses_weak, "b", linestyle = 'dashed', label="total")
plt.plot(epoch, losses_phys_weak, linestyle = 'dashed', label="physics")
plt.plot(epoch, losses_data_weak, linestyle = 'dashed', label="data")
plt.plot(epoch, losses_IC_weak, linestyle = 'dashed', label="IC")
plt.legend()
plt.xlabel("Updates"), plt.ylabel("Loss")
plt.show()
fig.savefig("task_2_5_losses_weak.pdf", bbox_inches="tight")

fig = plt.figure()
plt.plot(epoch, losses, "b", label="total")
plt.plot(epoch, losses_phys, label="physics")
plt.plot(epoch, losses_data, label="data")
plt.plot(epoch, losses_IC, label="IC")
plt.legend()
plt.xlabel("Updates"), plt.ylabel("Loss")
plt.show()
fig.savefig("task_2_5_losses.pdf", bbox_inches="tight")

# Evaluate on training data
net.eval()
t0 = 0
t_end = 1
t_smooth = np.linspace(t0, t_end, 1000).reshape(-1, 1).astype("float32")
t_smooth_t = torch.from_numpy(t_smooth)
x_net = net(t_smooth_t)
x_net_weak = net_weak(t_smooth_t)
x_true = closedHarmonicSolution(t_smooth, p)

fig = plt.figure()
plt.plot(t_smooth, x_true, label="True solution")
plt.plot(t_smooth, x_net.data.numpy(), label="FNN solution")
plt.plot(t_smooth, x_net_weak.data.numpy(), linestyle = 'dashed', label="FNN solution (weak)")
plt.legend()
plt.xlabel("Time"), plt.ylabel("Mass displacement")
plt.xticks(np.arange(0, 1, 0.1))
plt.show()
<<<<<<< Updated upstream
=======

fig.savefig("task_2_5_result.pdf", bbox_inches="tight")

>>>>>>> Stashed changes
