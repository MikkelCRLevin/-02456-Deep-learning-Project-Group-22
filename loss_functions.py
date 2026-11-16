import numpy as np
import torch
""" Analytical functions to calculate the three different loss terms used in the PINN """

# Data loss (TENSORS)
def data_loss(y, x, W1, W2, b1, b2):
    a = W1 * x + b1
    y_net = sum(W2 * torch.tanh(a)) + b2
    return (y - y_net) ** 2

# IC loss (TENSORS)
def IC_loss(W1, W2, b1, b2):
    NN0 = (sum(W2 * torch.tanh(b1)) + b2 - 1) ** 2
    sech2 = (1 - torch.tanh(b1) ** 2)
    dNNt0 = (sum(W2 * sech2 * W1)) ** 2

    return NN0 + dNNt0

# physics loss (TENSORS)
def phys_loss(x, W1, W2, b1, b2, mu, m, k):
    a = W1 * x + b1
    sech2 = (1 - torch.tanh(a) ** 2)
    dNNtt = sum(W2 * (-2 * torch.tanh(a) * sech2) * W1**2)
    dNNt = sum(W2 * sech2 * W1)
    NN = sum(W2 * torch.tanh(a)) + b2

    return (dNNtt + mu/m*dNNt + k/m*NN)**2


# ANALYTICAL DERIVATIVE
def dL_physdb1_analytic(t, W1, W2, b1, b2, mu, k):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum(W2*np.tanh(a)) + k*b2
    total1 = term1 + term2 + term3

    term12 = -2*W2*W1**2*((1-np.tanh(a)**2)**2 -2*np.tanh(a)**2*(1-np.tanh(a)**2))
    term22 = mu*(W2*W1*(-2*(1-np.tanh(a)**2)*np.tanh(a)))
    term32 = k*(W2*(1-np.tanh(a)**2))

    total2 = term12 + term22 + term3
    return 2*total1*total2

# ANALYTICAL DERIVATIVE
def dL_physdb2_analytic(t, W1, W2, b1, b2, mu, k):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum(W2*np.tanh(a)) + k*b2
    total1 = term1 + term2 + term3

    return 2*total1*k

# ANALYTICAL DERIVATIVE
def dL_physdW1_analytic(t, W1, W2, b1, b2, mu, k):
    a = W1 * t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum(W2*np.tanh(a)) + k*b2
    total1 = term1 + term2 + term3

    term12 = -2*W2*W1**2*(1-np.tanh(a)**2)**2*t + 4*W2*W1**2*np.tanh(a)**2*(1-np.tanh(a)**2)*t - 4*W1*W2*np.tanh(a)*(1-np.tanh(a)**2)
    term22 = mu*(-2*W2*W1*np.tanh(a)*(1-np.tanh(a)**2)*t+W2*(1-np.tanh(a)**2))
    term32 = k*(W2*(1-np.tanh(a)**2)*t)

    total2 = term12 + term22 + term32
    return 2*total1*total2


# ANALYTICAL DERIVATIVE
def dL_physdW2_analytic(t, W1, W2, b1, b2, mu, k):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum((W2*np.tanh(a)))+ k*b2
    total1 = term1 + term2 + term3
    term12 = -2*W1**2*np.tanh(a)*(1-np.tanh(a)**2)
    term22 = mu*((1-np.tanh(a)**2)*W1)
    term32 = k*np.tanh(a)

    total2 = term12 + term22 + term32
    return 2*total1*total2



# # List of points (given as t-values) 
# t_list = np.random.randint(N, size=runs)
# W1phys = np.zeros(N)
# W2phys = np.zeros(N)
# B1phys = np.zeros(N)
# B2phys = 0
# for i in range(runs):
#     t = t_list[i]
#     W1 = W1_list[:, i]
#     W2 = W2_list[:, i]
#     b1 = b1_list[:, i]
#     b2 = b2_list[i]

#     W1phys += dL_physdW1_analytic(t, W1, W2, b1, b2, mu, k)
#     W2phys += dL_physdW2_analytic(t, W1, W2, b1, b2, mu, k)
#     B1phys += dL_physdb1_analytic(t, W1, W2, b1, b2, mu, k)
#     B2phys += dL_physdb2_analytic(t, W1, W2, b1, b2, mu, k)


# dphys_dw1, dphys_dw2, dphys_db1, dphys_db2 = 1sum(W1phys)/runs, sum(W2phys)/runs, sum(B1phys)/runs, B2phys/runs

