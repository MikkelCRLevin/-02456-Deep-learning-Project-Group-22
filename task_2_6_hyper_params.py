import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter

torch.manual_seed(0)

assert torch.backends.mps.is_available(), "MPS is not available on this machine"
mps_device = torch.device("mps")
torch.set_default_device(mps_device)

# Import training data from Task 2.1
from Task_2_1 import t, x, p, closedHarmonicSolution, mu, k, m

# Import loss functions (vectorized version: one call handles all points)
from loss_functions import data_loss, IC_loss, phys_loss

# MPS has no float64, so keep everything float32
x = torch.from_numpy(x.reshape(-1, 1).astype('float32')).to(mps_device)   # (N,1)
t = torch.from_numpy(t.reshape(-1, 1).astype('float32')).to(mps_device)   # (N,1)

SHOW_PLOTS = False 
os.makedirs("Plots", exist_ok=True)

""" Define simple NN with one hidden layer and tanh activation """
output_size = 1
num_l1 = 50
input_size = 1


class Net(nn.Module):

    def __init__(self, num_features, num_hidden, num_output):
        super(Net, self).__init__()
        # input layer
        self.W_1 = Parameter(init.kaiming_uniform_(torch.empty(num_hidden, num_features, device=mps_device)))
        self.b_1 = Parameter(init.constant_(torch.empty(num_hidden, device=mps_device), 0))
        # hidden layer
        self.W_2 = Parameter(init.kaiming_uniform_(torch.empty(num_output, num_hidden, device=mps_device)))
        self.b_2 = Parameter(init.constant_(torch.empty(num_output, device=mps_device), 0))
        self.activation = torch.nn.Tanh()

    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        x = F.linear(x, self.W_2, self.b_2)
        return x


num_epochs = 3000

lambda_IC_list = [0.1, 0.001, 0.0001, 0.00001]
lambda_phys_list = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
lr_list = [1e-1]
col_points_list = [50, 100, 200]

# Evaluation grid (note: training data only covers t in [0, 0.5]; [0.5, 1] is extrapolation)
t_smooth = np.linspace(0, 1, 1000).reshape(-1, 1).astype('float32')
t_smooth_t = torch.from_numpy(t_smooth).to(mps_device)
x_true = closedHarmonicSolution(t_smooth, p)

run = 0
for lambda_IC in lambda_IC_list:
    for lambda_phys in lambda_phys_list:
        for col_points in col_points_list:
            for lr in lr_list:
                net = Net(input_size, num_l1, output_size)
                t_col = torch.linspace(0, 1, steps=col_points, device=mps_device).reshape(-1, 1)
                optimizer = optim.Adam(net.parameters(), lr=lr)

                losses, losses_phys, losses_data, losses_IC = [], [], [], []
                title = f"lr = {lr}, col_points = {col_points}, lambda_phys = {lambda_phys}, lambda_IC = {lambda_IC}"

                for epoch in range(num_epochs):
                    net.train()
                    optimizer.zero_grad()

                    W_1 = net.W_1.flatten()
                    b_1 = net.b_1.flatten()
                    W_2 = net.W_2.flatten()
                    b_2 = net.b_2.flatten()

                    assert len(W_1) == num_l1 and len(W_2) == num_l1
                    assert len(b_1) == num_l1 and len(b_2) == output_size

                    loss_data = data_loss(x.squeeze(-1), t, W_1, W_2, b_1, b_2).mean()
                    loss_physics = phys_loss(t_col, W_1, W_2, b_1, b_2, mu, m, k).mean()
                    loss_IC = IC_loss(W_1, W_2, b_1, b_2)

                    loss = loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

                    loss.backward()
                    optimizer.step()

                    losses.append(loss.item())
                    losses_phys.append((lambda_phys * loss_physics).item())
                    losses_data.append(loss_data.item())
                    losses_IC.append((lambda_IC * loss_IC).item())

                    if epoch % 500 == 0:
                        print(f"[run {run}] Epoch {epoch+1} : Train Loss {losses[-1]}")

                epochs = np.arange(1, num_epochs + 1)
                plt.figure()
                plt.plot(epochs, losses, 'b', label='total')
                plt.plot(epochs, losses_phys, label='physics')
                plt.plot(epochs, losses_data, label='data')
                plt.plot(epochs, losses_IC, label='IC')
                plt.yscale('log')
                plt.legend()
                plt.xlabel('Updates'), plt.ylabel('Loss')
                plt.title(title)
                if SHOW_PLOTS:
                    plt.show()
                else:
                    plt.savefig(f"Plots/run{run:03d}_loss.png", dpi=100)
                    plt.close()

                # Evaluate
                net.eval()
                with torch.no_grad():
                    x_net = net(t_smooth_t).cpu().numpy()

                plt.figure()
                plt.plot(t_smooth, x_true, label='True solution')
                plt.plot(t_smooth, x_net, label='FNN solution')
                plt.plot(t.cpu().numpy(), x.cpu().numpy(), 'o', label='Training points')
                plt.legend()
                plt.xlabel('Time'), plt.ylabel('Mass displacement')
                plt.xticks(np.arange(0, 1.1, 0.1))
                plt.title(title)
                if SHOW_PLOTS:
                    plt.show()
                else:
                    plt.savefig(f"Plots/run{run:03d}_solution.png", dpi=100)
                    plt.close()

                run += 1