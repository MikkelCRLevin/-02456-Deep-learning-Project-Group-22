import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim

import numpy as np
import matplotlib.pyplot as plt

# Import loss functions
from loss_functions import phys_loss_mod_3

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


torch.manual_seed(0)


# Closed form sol.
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
lambda_data = 1
col_points = 200

lr = 0.001

num_epochs = 200

L= 10
T = 20
alpha = 1

# Parameters
p = [L, alpha]


# DATA GENERATION
tvals= np.linspace(0, T, res).astype("float32")
xvals = np.linspace(0, L/2, n_traj).astype("float32")
mus = np.zeros((len(xvals), len(tvals))).astype("float32")
for x0 in range(len(xvals)):
    mus[x0] = mu(xvals[x0], tvals, alpha, L)

Y = torch.tensor(mus.flatten()).to(device)

X= np.vstack((np.repeat(xvals[0], len(tvals)),tvals) ).T
for i in range(1,len(xvals)):
    X = np.concatenate((X, np.vstack((np.repeat(xvals[i], len(tvals)),tvals)).T), axis=0)

X = torch.from_numpy(X).to(device).requires_grad_(True)


# Collocation points
t_col = torch.linspace(0, T+T, col_points)
x_col = torch.linspace(0, L, 50)
X_col= np.vstack((np.repeat(x_col[0], len(t_col)),t_col) ).T
for i in range(1,len(x_col)):
    X_col = np.concatenate((X_col, np.vstack((np.repeat(x_col[i], len(t_col)),t_col)).T), axis=0)

X_col = torch.from_numpy(X_col).to(device).requires_grad_(True)

## Network

class Net(nn.Module):

    def __init__(self, hid_num=128):
        super(Net, self).__init__()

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

## Best hyper parameters from the search
best_cfg = {"lambda_IC": 1, "lambda_phys": 0.001, "hid_num": 128, "line_search_fn": None}


def train(lambda_IC, lambda_phys, hid_num, line_search_fn):
    torch.manual_seed(0)
    net = Net(hid_num).to(device)

    optimizer = optim.LBFGS(net.parameters(), lr=1, line_search_fn=line_search_fn)
    criterion = nn.MSELoss()
    ic_mask = (X[:,1] == 0).detach()   # initial condition points (t = 0)

    ### Add the closure function to calculate the gradient.
    closure_losses = []
    def closure():
        optimizer.zero_grad()

        output = X[:,0]*(L-X[:,0])*net(X).T

        loss_physics_array = phys_loss_mod_3(net, X_col, p)
        loss_IC_array = (output.flatten()[ic_mask] - torch.sin(torch.pi * X[ic_mask,0] / L))**2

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

    # Build the training loop
    # setting up lists for handling loss/accuracy
    losses = []
    losses_phys = []
    losses_data = []
    losses_IC = []
    losses_L2 = []

    for epoch in range(num_epochs):
        # Forward -> Backprob -> Update params
        net.train()

        optimizer.step(closure)

        # Only take the last records
        all_losses = closure_losses[-1]
        losses.append(all_losses["total"])
        losses_phys.append(lambda_phys * all_losses["physics"])
        losses_data.append(lambda_data * all_losses["data"])
        losses_IC.append(lambda_IC * all_losses["IC"])
        losses_L2.append(rel_l2_error(net))   # rel. L2 error vs closed form

        if epoch % 10 == 0:
            print(f"  epoch {epoch+1} : train loss {losses[-1]}", flush=True)

    return net, losses_phys, losses_data, losses_IC, losses, losses_L2


def rel_l2_error(net):
    # relative L2 error vs closed form on x in [0, L], t in [0, 2T]
    net.eval()
    xg, tg = np.meshgrid(np.linspace(0, L, 21), np.linspace(0, T*2, 200), indexing="ij")
    grid_pts = torch.from_numpy(np.stack((xg.ravel(), tg.ravel()), 1).astype("float32")).to(device)
    with torch.no_grad():
        pred = (grid_pts[:,0] * (L - grid_pts[:,0]) * net(grid_pts).T).flatten().cpu().numpy()
    true = mu(xg.ravel(), tg.ravel(), alpha, L)
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))

import os
model_path = "task_3_3_lbfgs_model.pt"
ckpt = torch.load(model_path, map_location=device, weights_only=False) if os.path.exists(model_path) else None

if ckpt is not None and "losses_L2" in ckpt and ckpt["cfg"] == best_cfg and ckpt["num_epochs"] == num_epochs:
    net = Net(best_cfg["hid_num"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    losses_phys, losses_data, losses_IC, losses, losses_L2 = ckpt["losses_phys"], ckpt["losses_data"], ckpt["losses_IC"], ckpt["losses"], ckpt["losses_L2"]
    print("Loaded trained model from", model_path)
else:
    net, losses_phys, losses_data, losses_IC, losses, losses_L2 = train(**best_cfg)
    torch.save({"state_dict": net.state_dict(), "cfg": best_cfg, "num_epochs": num_epochs,
                "losses_phys": losses_phys, "losses_data": losses_data,
                "losses_IC": losses_IC, "losses": losses, "losses_L2": losses_L2}, model_path)
    print("Saved trained model to", model_path)
print("rel. L2 error:", rel_l2_error(net))


epoch = np.arange(1, num_epochs+1)
fig = plt.figure()
plt.legend(fontsize=14)
plt.plot(epoch, losses, 'b', label = 'total')
plt.plot(epoch, losses_phys, label = 'physics')
plt.plot(epoch, losses_data, label = 'data')
plt.plot(epoch, losses_IC, label = 'IC')
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.legend()
plt.xlabel('Updates', fontsize=20), plt.ylabel('Loss', fontsize=20)
plt.show()
fig.savefig("Plots/LBFGSloss.pdf", bbox_inches="tight")

fig = plt.figure()
plt.semilogy(epoch, losses_L2)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.xlabel('Updates', fontsize=20), plt.ylabel('Relative L2 error', fontsize=20)
plt.show()
fig.savefig("Plots/LBFGSL2_epochs.pdf", bbox_inches="tight")

# Relative L2 error vs closed form over time (norm over x in [0, L] at each t)
net.eval()
xg, tg = np.meshgrid(np.linspace(0, L, 21), np.linspace(0, T*2, 200), indexing="ij")
pts = torch.from_numpy(np.stack((xg.ravel(), tg.ravel()), 1).astype("float32")).to(device)
with torch.no_grad():
    pred = (pts[:,0] * (L - pts[:,0]) * net(pts).T).flatten().cpu().numpy().reshape(xg.shape)
true = mu(xg, tg, alpha, L)
err_t = np.linalg.norm(pred - true, axis=0) / np.linalg.norm(true, axis=0)

fig = plt.figure()
plt.semilogy(tg[0], err_t)
plt.axvline(T, color="k", linestyle=":", label="end of training data (t=T)")
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.legend()
plt.xlabel('Time', fontsize=20), plt.ylabel('Relative L2 error', fontsize=20)
plt.show()
fig.savefig("Plots/LBFGSL2.pdf", bbox_inches="tight")

# Evaluate on training data
net.eval()

# Evaluation points
tvals2 = np.linspace(0, T*2, 1000).astype('float32')
xvals = np.linspace(0, L/2, 5).astype('float32')

L_2 = 0

fig = plt.figure()

for x0 in xvals:
    res = np.vstack((np.repeat(x0, len(tvals2)), tvals2)).T
    res = torch.from_numpy(res).float().to(device)
    x_net = (res[:,0] * (L - res[:,0]) * net(res).T).detach().cpu().numpy().flatten()
    x_true = mu(x0, tvals2, alpha, L)

    L_2 += sum((x_net - x_true)**2/len(x_net))

    p1 = plt.plot(tvals2, x_true, label=f'x={x0:.2f}')
    if x0==0:
        plt.plot(tvals2, x_net, '--', linewidth = 4, color="purple")
    else:
        plt.plot(tvals2, x_net, '--', color=p1[0].get_color())

print(L_2)

plt.legend(fontsize=14)
plt.xlabel('Time', fontsize=20)
plt.ylabel('u(x,t) (Temperature)', fontsize=20)
plt.scatter(X[:,1].detach().cpu().numpy(), Y.detach().cpu().numpy(), s=20, marker="*")
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.tight_layout()
fig.set_figwidth(12)
fig.set_figheight(5)
plt.show()

fig.savefig("Plots/LBFGSres.pdf", bbox_inches="tight")
