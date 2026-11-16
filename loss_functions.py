import numpy as np
import torch

""" Analytical functions to calculate the three different loss terms used in the PINN."""


# Data loss (TENSORS)
# y: targets, shape () / (1,) for one point or (N,) for a batch
# x: inputs (time), shape (1,) for one point or (N,1) for a batch
def data_loss(y, x, W1, W2, b1, b2):
    a = W1 * x + b1
    y_net = (W2 * torch.tanh(a)).sum(-1) + b2
    return (y - y_net) ** 2


# IC loss (TENSORS)
def IC_loss(W1, W2, b1, b2):
    NN0 = ((W2 * torch.tanh(b1)).sum() + b2 - 1) ** 2
    sech2 = 1 - torch.tanh(b1) ** 2
    dNNt0 = ((W2 * sech2 * W1).sum()) ** 2

    return NN0 + dNNt0


# physics loss (TENSORS)
# x: collocation time, shape (1,) for one point or (C,1) for a batch
def phys_loss(x, W1, W2, b1, b2, mu, m, k):
    a = W1 * x + b1
    th = torch.tanh(a)
    sech2 = 1 - th**2
    dNNtt = (W2 * (-2 * th * sech2) * W1**2).sum(-1)
    dNNt = (W2 * sech2 * W1).sum(-1)
    NN = (W2 * th).sum(-1) + b2

    return (dNNtt + mu / m * dNNt + k / m * NN) ** 2


# # ANALYTICAL DERIVATIVE
# def dL_physdb1_analytic(t, W1, W2, b1, b2, mu, k):
#     a = W1*t + b1

#     term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
#     term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
#     term3 = k*sum(W2*np.tanh(a)) + k*b2
#     total1 = term1 + term2 + term3

#     term12 = -2*W2*W1**2*((1-np.tanh(a)**2)**2 -2*np.tanh(a)**2*(1-np.tanh(a)**2))
#     term22 = mu*(W2*W1*(-2*(1-np.tanh(a)**2)*np.tanh(a)))
#     term32 = k*(W2*(1-np.tanh(a)**2))

#     total2 = term12 + term22 + term32   # FIX: was `+ term3` (the residual's k*NN term), should be term32
#     return 2*total1*total2

# # ANALYTICAL DERIVATIVE
# def dL_physdb2_analytic(t, W1, W2, b1, b2, mu, k):
#     a = W1*t + b1

#     term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
#     term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
#     term3 = k*sum(W2*np.tanh(a)) + k*b2
#     total1 = term1 + term2 + term3

#     return 2*total1*k

# # ANALYTICAL DERIVATIVE
# def dL_physdW1_analytic(t, W1, W2, b1, b2, mu, k):
#     a = W1 * t + b1

#     term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
#     term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
#     term3 = k*sum(W2*np.tanh(a)) + k*b2
#     total1 = term1 + term2 + term3

#     term12 = -2*W2*W1**2*(1-np.tanh(a)**2)**2*t + 4*W2*W1**2*np.tanh(a)**2*(1-np.tanh(a)**2)*t - 4*W1*W2*np.tanh(a)*(1-np.tanh(a)**2)
#     term22 = mu*(-2*W2*W1*np.tanh(a)*(1-np.tanh(a)**2)*t+W2*(1-np.tanh(a)**2))
#     term32 = k*(W2*(1-np.tanh(a)**2)*t)

#     total2 = term12 + term22 + term32
#     return 2*total1*total2


# # ANALYTICAL DERIVATIVE
# def dL_physdW2_analytic(t, W1, W2, b1, b2, mu, k):
#     a = W1*t + b1

#     term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
#     term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
#     term3 = k*sum((W2*np.tanh(a)))+ k*b2
#     total1 = term1 + term2 + term3
#     term12 = -2*W1**2*np.tanh(a)*(1-np.tanh(a)**2)
#     term22 = mu*((1-np.tanh(a)**2)*W1)
#     term32 = k*np.tanh(a)

#     total2 = term12 + term22 + term32
#     return 2*total1*total2
