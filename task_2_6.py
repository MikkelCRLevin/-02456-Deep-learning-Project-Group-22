import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter

torch.manual_seed(0)

# Import training data from Task 2.1
from Task_2_1 import t, x, p, closedHarmonicSolution, mu, k, m

# Import loss functions
from loss_functions import data_loss, IC_loss, phys_loss

x = x.reshape(-1,1).astype('float32')
t = t.reshape(-1,1).astype('float32')
x = torch.from_numpy(x)
t = torch.from_numpy(t)

""" Define simple NN and hyper parameters """
from net import net, input_size, num_l1, output_size, lambda_IC, lambda_phys, col_points, num_epochs, lr

optimizer = optim.Adam(net.parameters(), lr=lr) # Try with Adam

# Build the training loop

# setting up lists for handling loss/accuracy
losses = []
losses_phys = []
losses_data = []
losses_IC = []

data_points = len(t)
t_col = torch.linspace(0, 1, steps=col_points)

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
    b_1  = param_list[1].flatten()
    W_2  = param_list[2].flatten()
    b_2 = param_list[3].flatten()

    # Check that the sizes are correct
    assert len(W_1) == num_l1
    assert len(W_2) == num_l1
    assert len(b_1) == num_l1
    assert len(b_2) == output_size


    # compute gradients given loss
    loss_data_array = torch.zeros(data_points)
    loss_physics_array = torch.zeros(col_points)
    
    for i in range(data_points):
        # Data loss (L_d)
        loss_data_array[i] = data_loss(x[i], t[i], W_1, W_2, b_1, b_2)
        
    for j in range(col_points):
        # Physics loss (no collocation points used yet. Only calculated in data points)
        loss_physics_array[j] = phys_loss(t_col[j], W_1, W_2, b_1, b_2, mu, m, k)


    # Boundary/IC loss (L_IC)
    loss_IC = IC_loss(W_1, W_2, b_1, b_2)
    loss_data = torch.sum(loss_data_array)/data_points
    loss_physics = torch.sum(loss_physics_array)/col_points

    # Total PINN loss (L)
    loss =  loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

    # loss = criterion(output, x)

    loss.backward()
    optimizer.step()

    losses.append(loss.data.numpy())
    losses_phys.append(lambda_phys * loss_physics.data.numpy())
    losses_data.append(loss_data.data.numpy())
    losses_IC.append(lambda_IC * loss_IC.data.numpy())
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch+1} : Train Loss {losses[-1]}")

epoch = np.arange(1, num_epochs+1)

fig = plt.figure()
plt.plot(epoch, losses, 'b', label = 'total')
plt.plot(epoch, losses_phys, label = 'physics')
plt.plot(epoch, losses_data, label = 'data')
plt.plot(epoch, losses_IC, label = 'IC')
plt.legend()
plt.xlabel('Updates'), plt.ylabel('Loss')
plt.show()

fig.savefig("Plots/task_2_6_losses.pdf", bbox_inches="tight")


# Evaluate on training data
net.eval()
t0 = 0
t_end = 1
t_smooth = np.linspace(t0, t_end, 1000).reshape(-1,1).astype('float32')
t_smooth_t = torch.from_numpy(t_smooth)
x_net = net(t_smooth_t)
x_true = closedHarmonicSolution(t_smooth, p)

fig = plt.figure()
plt.plot(t_smooth, x_true, label = 'True solution')
plt.plot(t_smooth, x_net.data.numpy(), label = 'FNN solution')
plt.legend()
plt.xlabel('Time'), plt.ylabel('Mass displacement')
plt.xticks(np.arange(0, 1, 0.1))
plt.show()

fig.savefig("Plots/task_2_6_result.pdf", bbox_inches="tight")
