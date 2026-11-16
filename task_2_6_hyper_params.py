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

""" Define simple NN with one hidden layer and tanh activation """
# code from notebook in week 3 is used (3.4 FFN MNIST.ipynb) to define the NN and build the traning loop (negleting the batches)
# Define network
# Hyperparameters
output_size = 1
num_l1 = 50
input_size = 1

# Define network
class Net(nn.Module):

    def __init__(self, num_features, num_hidden, num_output):
        super(Net, self).__init__()  
        # input layer
        self.W_1 = Parameter(init.kaiming_uniform_(torch.Tensor(num_hidden, num_features)))
        self.b_1 = Parameter(init.constant_(torch.Tensor(num_hidden), 0))
        # hidden layer
        self.W_2 = Parameter(init.kaiming_uniform_(torch.Tensor(num_output, num_hidden)))
        self.b_2 = Parameter(init.constant_(torch.Tensor(num_output), 0))
        # define activation function in constructor
        self.activation = torch.nn.Tanh()

    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        x = F.linear(x, self.W_2, self.b_2)
        return x

net = Net(input_size, num_l1, output_size)


# Build the training loop

# setting hyperparameters and gettings epoch sizes
num_epochs = 1000


# Create weighting parameters
lambda_IC_list = [0.1, 0.0001]
lambda_phys_list = [0.00001, 0.000001, 0.0000001]
lr_list = [1e-1, 1e-2, 1e-3]

data_points = len(t)
col_points_list = [50, 100, 200]

for lambda_IC in lambda_IC_list:
    for lambda_phys in lambda_phys_list:
        for col_points in col_points_list:
            for lr in lr_list:
                t_col = torch.linspace(0, 1, steps=col_points)
                optimizer = optim.Adam(net.parameters(), lr=lr) # Try with Adam
                # setting up lists for handling loss/accuracy
                losses = []
                losses_phys = []
                losses_data = []
                losses_IC = []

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
                plt.figure()
                plt.plot(epoch, losses, 'b', label = 'total')
                plt.plot(epoch, losses_phys, label = 'physics')
                plt.plot(epoch, losses_data, label = 'data')
                plt.plot(epoch, losses_IC, label = 'IC')
                plt.legend()
                plt.xlabel('Updates'), plt.ylabel('Loss')
                plt.title(f"lr = {lr}, col_points = {col_points}, lambda_phys = {lambda_phys}, lambda_IC = {lambda_IC}")
                plt.show()


                # Evaluate on training data
                net.eval()
                t0 = 0
                t_end = 1
                t_smooth = np.linspace(t0, t_end, 1000).reshape(-1,1).astype('float32')
                t_smooth_t = torch.from_numpy(t_smooth)
                x_net = net(t_smooth_t)
                x_true = closedHarmonicSolution(t_smooth, p)

                plt.figure()
                plt.plot(t_smooth, x_true, label = 'True solution')
                plt.plot(t_smooth, x_net.data.numpy(), label = 'FNN solution')
                plt.legend()
                plt.xlabel('Time'), plt.ylabel('Mass displacement')
                plt.xticks(np.arange(0, 1, 0.1))
                plt.title(f"lr = {lr}, col_points = {col_points}, lambda_phys = {lambda_phys}, lambda_IC = {lambda_IC}")
                plt.show()

