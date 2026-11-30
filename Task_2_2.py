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
from Task_2_1 import t, x, p, closedHarmonicSolution

x = x.reshape(-1, 1).astype("float32")
t = t.reshape(-1, 1).astype("float32")
x = torch.from_numpy(x)
t = torch.from_numpy(t)

""" Define simple NN with one hidden layer and tanh activation """
# code from notebook in week 3 is used (3.4 FFN MNIST.ipynb) to define the NN and build the traning loop (negleting the batches)
# Define network
# Hyperparameters
output_size = 1
num_l1 = 512
input_size = 1


# Define network
class Net(nn.Module):

    def __init__(self, num_features, num_hidden, num_output):
        super(Net, self).__init__()
        # input layer
        self.W_1 = Parameter(
            init.kaiming_uniform_(torch.Tensor(num_hidden, num_features))
        )
        self.b_1 = Parameter(init.constant_(torch.Tensor(num_hidden), 0))
        # hidden layer
        self.W_2 = Parameter(
            init.kaiming_uniform_(torch.Tensor(num_output, num_hidden))
        )
        self.b_2 = Parameter(init.constant_(torch.Tensor(num_output), 0))
        # define activation function in constructor
        self.activation = torch.nn.Tanh()

    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        x = F.linear(x, self.W_2, self.b_2)
        return x


net = Net(input_size, num_l1, output_size)

optimizer = optim.Adam(net.parameters(), lr=0.01)  # Try with Adam
criterion = nn.MSELoss()

# Build the training loop

# setting hyperparameters and gettings epoch sizes
num_epochs = 3000

# setting up lists for handling loss/accuracy
losses = []

for epoch in range(num_epochs):
    # Forward -> Backprob -> Update params
    ## Train
    loss = 0
    net.train()
    optimizer.zero_grad()

    output = net(t)

    # compute gradients given loss
    loss = criterion(output, x)
    loss.backward()
    optimizer.step()

    losses.append(loss.data.numpy())

    if epoch % 10 == 0:
        print(f"Epoch {epoch+1} : Train Loss {losses[-1]}")

epoch = np.arange(1, num_epochs + 1)
fig = plt.figure()
plt.plot(epoch, losses, "b")
plt.legend(["Training loss"])
plt.xlabel("Updates"), plt.ylabel("Loss")
fig.set_figwidth(10)
fig.set_figheight(4)
plt.show()


# Evaluate on training data
net.eval()
t0 = 0
t_end = 1
t_smooth = np.linspace(t0, t_end, 1000).reshape(-1, 1).astype("float32")
t_smooth_t = torch.from_numpy(t_smooth)
x_net = net(t_smooth_t)
x_true = closedHarmonicSolution(t_smooth, p)

fig = plt.figure()
plt.plot(t_smooth, x_true, label="True solution")
plt.plot(t_smooth, x_net.data.numpy(), label="FNN solution")
plt.legend(fontsize=16)
plt.xlabel("Time", size=16), plt.ylabel("Mass displacement", size=16)
plt.xticks(np.arange(0, 1, 0.1))
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.show()

fig.savefig("Plots/NN_2_2.pdf", bbox_inches="tight")
