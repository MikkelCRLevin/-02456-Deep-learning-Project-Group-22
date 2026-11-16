# Import modules
import numpy as np
import random as rng

""" Create derivative functions """


# Using the finite difference method for dLPhys / dW1n
def dL_PhysdW1(t, W1, W2, b1, b2, epsilon, n, p):
    m, mu, k = p
    W1_plus, W1_minus = np.copy(W1), np.copy(W1)
    W1_plus[n] += epsilon
    W1_minus[n] -= epsilon

    a_plus = W1_plus * t + b1
    a_minus = W1_minus * t + b1

    L_plus = (
        sum(W2 * (-2 * np.tanh(a_plus) * (1 - np.tanh(a_plus) ** 2)) * W1_plus**2)
        + mu * sum(W2 * (1 - np.tanh(a_plus) ** 2) * W1_plus)
        + k * (sum(W2 * np.tanh(a_plus)) + b2)
    ) ** 2
    L_minus = (
        sum(W2 * (-2 * np.tanh(a_minus) * (1 - np.tanh(a_minus) ** 2)) * W1_minus**2)
        + mu * sum(W2 * (1 - np.tanh(a_minus) ** 2) * W1_minus)
        + k * (sum(W2 * np.tanh(a_minus)) + b2)
    ) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dLPhys / dW1n
def dL_PhysdW1_analytic(t, W1, W2, b1, b2, n, p):
    m, mu, k = p
    a = W1 * t + b1

    term1 = sum(W2 * (-2 * np.tanh(a) * (1 - np.tanh(a) ** 2)) * W1**2)
    term2 = mu * sum(W2 * (1 - np.tanh(a) ** 2) * W1)
    term3 = k * sum(W2 * np.tanh(a)) + k * b2
    total1 = term1 + term2 + term3
    w1 = W1[n]
    w2 = W2[n]
    a = a[n]
    term12 = (
        -2 * w2 * w1**2 * (1 - np.tanh(a) ** 2) ** 2 * t
        + 4 * w2 * w1**2 * np.tanh(a) ** 2 * (1 - np.tanh(a) ** 2) * t
        - 4 * w1 * w2 * np.tanh(a) * (1 - np.tanh(a) ** 2)
    )
    term22 = mu * (
        -2 * w2 * w1 * np.tanh(a) * (1 - np.tanh(a) ** 2) * t
        + w2 * (1 - np.tanh(a) ** 2)
    )
    term32 = k * (w2 * (1 - np.tanh(a) ** 2) * t)

    total2 = term12 + term22 + term32
    return 2 * total1 * total2


# Using the finite difference method for dLdata / dW1n
def dL_datadW1(t, y, W1, W2, b1, b2, epsilon, n):
    W1_plus, W1_minus = np.copy(W1), np.copy(W1)
    W1_plus[n] += epsilon
    W1_minus[n] -= epsilon
    a_plus, a_minus = W1_plus * t + b1, W1_minus * t + b1

    L_plus = (y - sum((W2 * np.tanh(a_plus) + b2))) ** 2

    L_minus = (y - sum((W2 * np.tanh(a_minus) + b2))) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the finite difference method for dLIC / dW1n
def dL_ICdW1(t, y, W1, W2, b1, b2, epsilon, n):
    W1_plus, W1_minus = np.copy(W1), np.copy(W1)
    W1_plus[n] += epsilon
    W1_minus[n] -= epsilon

    L_plus = (sum(W2 * np.tanh(b1) + b2 - 1)) ** 2 + (
        sum(W2 * (1 - np.tanh(b1) ** 2) * W1_plus)
    ) ** 2

    L_minus = (sum(W2 * np.tanh(b1) + b2 - 1)) ** 2 + (
        sum(W2 * (1 - np.tanh(b1) ** 2) * W1_minus)
    ) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dLdata / dW1n
def dL_datadW1_analytic(t, y, W1, W2, b1, b2, n):
    a = W1 * t + b1
    aj = W1[n] * t + b1[n]
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * W2[n] * (1 - np.tanh(aj) ** 2) * t


# Using the analytical derived derivative for dLIC / dW1n
def dL_ICdW1_analytic(t, y, W1, W2, b1, b2, n):
    return 2 * sum(W2 * (1 - np.tanh(b1) ** 2) * W1) * W2[n] * (1 - np.tanh(b1[n]) ** 2)


p = [1, 5, 500]

np.random.seed(10)
runs = 10
N = 512
t_list = np.random.standard_normal(runs)
y_list = np.random.standard_normal(runs)
b1_list = np.random.standard_normal(size=(N, runs))
b2_list = np.random.standard_normal(runs)
W1_list = np.random.standard_normal(size=(N, runs))
W2_list = np.random.standard_normal(size=(N, runs))
epsilon = 0.00001

n_list = np.random.randint(512, size=10)

FDM_list = np.zeros(runs)
Ana_list = np.zeros(runs)
for i in range(runs):
    n = n_list[i]
    t = t_list[i]
    y = y_list[i]
    W1 = W1_list[:, i]
    W2 = W2_list[:, i]
    b1 = b1_list[:, i]
    b2 = b2_list[i]
    FDMW1Data = dL_datadW1(t, y, W1, W2, b1, b2, epsilon, n)
    FDMW1IC = dL_ICdW1(t, y, W1, W2, b1, b2, epsilon, n)
    FDMW1Phys = dL_PhysdW1(t, W1, W2, b1, b2, epsilon, n, p)

    FDM = FDMW1Data + FDMW1Phys + FDMW1IC

    AnaW1Data = dL_datadW1_analytic(t, y, W1, W2, b1, b2, n)
    AnaW1IC = dL_ICdW1_analytic(t, y, W1, W2, b1, b2, n)
    AnaW1Phys = dL_PhysdW1_analytic(t, W1, W2, b1, b2, n, p)

    Ana = AnaW1Data + AnaW1Phys + AnaW1IC

    FDM_list[i] = FDM
    Ana_list[i] = Ana

relative_error = abs((FDM_list - Ana_list) / FDM_list * 100)
print(relative_error)
print(sum(relative_error) / runs)
