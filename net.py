import torch
from torch import nn
from torch.nn.parameter import Parameter
import torch.nn.init as init
import torch.nn.functional as F

# Device switch: True -> Apple GPU (Metal / MPS), False -> CPU
USE_MPS = False
if USE_MPS:
    assert torch.backends.mps.is_available(), "MPS is not available on this machine"
device = torch.device("mps" if USE_MPS else "cpu")


def sync():
    if device.type == "mps":
        torch.mps.synchronize()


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

net = Net(input_size, num_l1, output_size).to(device)

net_weak = Net(input_size, num_l1, output_size).to(device)


# Hyperparameters
lambda_IC, lambda_phys = 0.001, 1e-7
col_points = 200
num_epochs = 3000
lr = 0.1

