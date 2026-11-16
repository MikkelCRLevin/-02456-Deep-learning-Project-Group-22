import numpy as np
""" Analytical functions to calculate the three different loss terms used in the PINN """

# Data loss
def data_loss(y, x, W1, W2, b1, b2):
    a = W1 * x + b1
    y_net = sum(W2 * np.tanh(a)) + b2
    return y - y_net

# IC loss
def IC_loss(y, W1, W2, b1, b2):
    NN0 = (sum(W2 * np.tanh(b1)) + b2 - 1) ** 2
    sech2 = (1 - np.tanh(b1) ** 2)
    dNNt0 = (sum(W2 * sech2 * W1)) ** 2

    return NN0 + dNNt0

def phys_loss(y, x, W1, W2, b1, b2, p):
    mu, m, k = p
    a = W1 * x + b1
    sech2 = (1 - np.tanh(a) ** 2)
    dNNtt = sum(W2 * (-2 * np.tanh(a) * sech2) * W1**2)
    dNNt = sum(W2 * sech2 * W1)
    NN = sum(W2 * np.tanh(a)) + b2

    return (dNNtt + mu/m*dNNt + k/m*NN)**2




