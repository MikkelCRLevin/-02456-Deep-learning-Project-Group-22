import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

import numpy as np
import matplotlib.pyplot as plt

from torch.nn.parameter import Parameter

torch.manual_seed(0)

# Import loss functions
from loss_functions import data_loss, IC_loss, phys_loss
import numpy as np
import matplotlib.pyplot as plt

def mu(x,t, alpha, L):
    return np.sin((np.pi * x)/L)*np.exp(-alpha*(np.pi/L)**2*t)


L=10    
T = 20
res = 20
alpha = 1
n_traj=5


""" Define simple NN and hyper parameters """

# Input / output dimensions
num_features = 2
num_output = 1

## Hyper parameters
lambda_IC, lambda_phys, lambda_data = 1, 10e-5, 1
col_points = 200

lr = 0.001

num_epochs = 300

L= 10
T = 20
alpha = 1

# Parameters
p = [L, alpha]

# physics loss modified (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def phys_loss_mod_3(net, x, p):
    L, alpha = p
    y_tilde = (x[:,0]*(L-x[:,0])*net(x).T).T
    dNNtx = torch.autograd.grad(
        y_tilde,
        x,
        grad_outputs=torch.ones_like(y_tilde),
        create_graph=True
    )[0]
    dNNx, dNNt = dNNtx[:, 0], dNNtx[:, 1]
    dNNxx = torch.autograd.grad(
        dNNx,
        x,
        grad_outputs=torch.ones_like(dNNx),
        create_graph=True
    )[0][:, 0]
    return (dNNt - alpha * dNNxx) ** 2


def data_loss_mod_3(y_tilde, y):
    return (y - y_tilde) ** 2


def IC_loss_mod_3(y_tilde, x, p):
    L, alpha = p
    idx = np.where(x[:, 1] == 0)  # Finding the initial conditions where t = 0
    y_tilde0 = (y_tilde.T)[idx]
    x0 = x[idx, 0].T
    return (y_tilde0 - torch.sin(torch.pi * x0 / L)) ** 2



# DATA GENERATION
tvals= np.linspace(0, T, res).astype("float32")
xvals = np.linspace(0, L/2, n_traj).astype("float32")
mus = np.zeros((len(xvals), len(tvals))).astype("float32")
for x0 in range(len(xvals)):
    mus[x0] = mu(xvals[x0], tvals, alpha, L)

Y = torch.tensor(mus.flatten())

X= np.vstack((np.repeat(xvals[0], len(tvals)),tvals) ).T
for i in range(1,len(xvals)):
    X = np.concatenate((X, np.vstack((np.repeat(xvals[i], len(tvals)),tvals)).T), axis=0)

X = torch.from_numpy(X).requires_grad_(True)


# Collocation points
t_col = torch.linspace(0, T+T, col_points)
x_col = torch.linspace(0, L, 50)
X_col= np.vstack((np.repeat(x_col[0], len(t_col)),t_col) ).T
for i in range(1,len(x_col)):
    X_col = np.concatenate((X_col, np.vstack((np.repeat(x_col[i], len(t_col)),t_col)).T), axis=0)

X_col = torch.from_numpy(X_col).requires_grad_(True)

## Network

class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()

        hid_num = 512
        num_hidden_layers = 1

        self.W = nn.ParameterList()
        self.b = nn.ParameterList()

        # first hidden layer
        self.W.append(nn.Parameter(torch.randn(hid_num, num_features)))
        self.b.append(nn.Parameter(torch.randn(hid_num)))

        # remaining hidden layers
        for i in range(num_hidden_layers - 1):
            self.W.append(nn.Parameter(torch.randn(hid_num, hid_num)))
            self.b.append(nn.Parameter(torch.randn(hid_num)))

        # output layer
        self.W_out = nn.Parameter(torch.randn(num_output, hid_num))
        self.b_out = nn.Parameter(torch.randn(num_output))

    def forward(self, x):

        for i in range(len(self.W)):
            x=  F.linear(x, self.W[i], self.b[i])
            x = F.tanh(x)

        return F.linear(x, self.W_out, self.b_out)

net = Net()

optimizer = optim.LBFGS(net.parameters(), lr=1)
criterion = nn.MSELoss()

# Build the training loop

# setting up lists for handling loss/accuracy
losses = []
losses_phys = []
losses_data = []
losses_IC = []

data_points = len(tvals)

### Add the closure function to calculate the gradient.
closure_losses = []
def closure():
    optimizer.zero_grad()
    
    output = X[:,0]*(L-X[:,0])*net(X).T

    loss_physics_array = phys_loss_mod_3(net, X_col, p)
    loss_IC_array = IC_loss_mod_3(output, X, p)

    loss_physics = loss_physics_array.sum() / (col_points * n_traj)
    loss_data = criterion(output.flatten(), Y)
    loss_IC = loss_IC_array.sum() / n_traj

    # Total PINN loss (L)
    loss =  lambda_data * loss_data + lambda_IC * loss_IC + lambda_phys * loss_physics

    closure_losses.append({
        "total": loss.detach().item(),
        "data": loss_data.detach().item(),
        "IC": loss_IC.detach().item(),
        "physics": loss_physics.detach().item(),
    })

    loss.backward()

    return loss

for epoch in range(num_epochs):
    # Forward -> Backprob -> Update params
        ## Train
        loss = 0
        net.train()
    
        train_loss = optimizer.step(closure)
    
        # Only take the last records
        all_losses = closure_losses[-1]
        losses.append(all_losses["total"])
        losses_phys.append(lambda_phys * all_losses["physics"])
        losses_data.append(lambda_data * all_losses["data"])
        losses_IC.append(lambda_IC * all_losses["IC"])
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch+1} : Train Loss {losses[-1]}")
    

epoch = np.arange(1, num_epochs+1)
plt.figure()
#plt.plot(epoch, losses, 'b', label = 'total')
plt.plot(epoch, losses_phys, label = 'physics')
plt.plot(epoch, losses_data, label = 'data')
plt.plot(epoch, losses_IC, label = 'IC')
plt.legend()
plt.xlabel('Updates'), plt.ylabel('Loss')
plt.show()


# Evaluate on training data
net.eval()


# Closed form sol.
def mu(x,t, alpha, L):
    return np.sin((np.pi * x)/L)*np.exp(-alpha*(np.pi/L)**2*t)

# Evaluation points
tvals2 = np.linspace(0, T*2, 1000).astype('float32')
xvals = np.linspace(0, L/2, 5).astype('float32')

fig = plt.figure(figsize=(12, 6))

for x0 in xvals:
    res = np.vstack((np.repeat(x0, len(tvals2)), tvals2)).T
    res = torch.from_numpy(res).float()
    x_net = (res[:,0] * (L - res[:,0]) * net(res).T).detach().numpy().flatten()
    x_true = mu(x0, tvals2, alpha, L)

    p1 = plt.plot(tvals2, x_true, label=f'x={x0:.2f}')
    if x0==0:
        plt.plot(tvals2, x_net, '--', linewidth = 4, color="purple")
    else:
        plt.plot(tvals2, x_net, '--', color=p1[0].get_color())

plt.legend(fontsize=14)
plt.xlabel('Time', fontsize=20)
plt.ylabel('u(x,t) (Temperature)', fontsize=20)
plt.scatter(X[:,1].detach().numpy(), Y.detach().numpy(), s=20, marker="*")
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.tight_layout()
plt.show()

#fig.savefig("res.pdf", bbox_inches="tight")
