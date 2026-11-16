import numpy as np
""" Analytical functions to calculate the three different loss terms used in the PINN """

# Data loss
def data_loss(y, x, W1, W2, b1, b2):
    n = len(x)
    a = W1 * x + b1
    y_net = sum(W2 * np.tanh(a)) + b2
    return np.sum((y - y_net) ** 2)/n

# IC loss
def IC_loss(W1, W2, b1, b2):
    NN0 = (sum(W2 * np.tanh(b1)) + b2 - 1) ** 2
    sech2 = (1 - np.tanh(b1) ** 2)
    dNNt0 = (sum(W2 * sech2 * W1)) ** 2

    return NN0 + dNNt0

# physics loss
def phys_loss(x, W1, W2, b1, b2, mu, m, k):
    n = len(x)
    a = W1 * x + b1
    sech2 = (1 - np.tanh(a) ** 2)
    dNNtt = sum(W2 * (-2 * np.tanh(a) * sech2) * W1**2)
    dNNt = sum(W2 * sech2 * W1)
    NN = sum(W2 * np.tanh(a)) + b2

    return np.sum((dNNtt + mu/m*dNNt + k/m*NN)**2)/n


# ANALYTICAL DERIVATIVE PHYSICS LOSS
def dL_physdb2_analytic(t, W1, W2, b1, b2, mu, k, j):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum(W2*np.tanh(a)) + k*b2
    total1 = term1 + term2 + term3

    return 2*total1*k

# ANALYTICAL DERIVATIVE
def dL_physdW1_analytic(t, W1, W2, b1, b2, mu, k, j):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum(W2*np.tanh(a)) + k*b2
    total1 = term1 + term2 + term3
    w1 = W1[j]
    w2 = W2[j]
    a = a[j]
    term12 = -2*w2*w1**2*(1-np.tanh(a)**2)**2*t + 4*w2*w1**2*np.tanh(a)**2*(1-np.tanh(a)**2)*t - 4*w1*w2*np.tanh(a)*(1-np.tanh(a)**2)
    term22 = mu*(-2*w2*w1*np.tanh(a)*(1-np.tanh(a)**2)*t+w2*(1-np.tanh(a)**2))
    term32 = k*(w2*(1-np.tanh(a)**2)*t)

    total2 = term12 + term22 + term32
    return 2*total1*total2


# ANALYTICAL DERIVATIVE
def dL_physdW2_analytic(t, W1, W2, b1, b2, mu, k, j):
    a = W1*t + b1

    term1 = sum(W2*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)
    term2 = mu*sum(W2*(1-np.tanh(a)**2)*W1)
    term3 = k*sum((W2*np.tanh(a)))+ k*b2
    total1 = term1 + term2 + term3
    w1 = W1[j]
    a = a[j]
    term12 = -2*w1**2*np.tanh(a)*(1-np.tanh(a)**2)
    term22 = mu*((1-np.tanh(a)**2)*w1)
    term32 = k*np.tanh(a)

    total2 = term12 + term22 + term32
    return 2*total1*total2

