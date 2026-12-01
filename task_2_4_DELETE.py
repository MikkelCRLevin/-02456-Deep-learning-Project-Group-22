# Import modules
import numpy as np

""" Create derivative functions """


# Using the finite difference method for dLdata / dW11
def dL_datadW1(t, y, W1, W2, b1, b2, epsilon, n):
    W1_plus, W1_minus = np.copy(W1), np.copy(W1)
    W1_plus[n] += epsilon
    W1_minus[n] -= epsilon
    a_plus, a_minus = W1_plus * t + b1, W1_minus * t + b1

    L_plus = (y - sum((W2 * np.tanh(a_plus) + b2))) ** 2

    L_minus = (y - sum((W2 * np.tanh(a_minus) + b2))) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dLdata / dW11
def dL_datadW1_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    aj = W1[0] * t + b1[0]
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * W2[0] * (1 - np.tanh(aj) ** 2) * t


# Using the finite difference method for dLdata / db11
def dL_datadb1(t, y, W1, W2, b1, b2, epsilon, n):
    b1_plus, b1_minus = np.copy(b1), np.copy(b1)
    b1_plus[n] += epsilon
    b1_minus[n] -= epsilon

    a_plus, a_minus = W1 * t + b1_plus, W1 * t + b1_minus

    L_plus = (y - sum((W2 * np.tanh(a_plus) + b2))) ** 2

    L_minus = (y - sum((W2 * np.tanh(a_minus) + b2))) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dLdata / db11
def dL_datadb1_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    aj = W1[0] * t + b1[0]
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * W2[0] * (1 - np.tanh(aj) ** 2)


# Using the finite difference method for dLIC / dW11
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


# Using the analytical derived derivative for dLIC / dW11
def dL_ICdW1_analytic(t, y, W1, W2, b1, b2):
    return 2 * W2[0] * (1 - np.tanh(b1[0]) ** 2) * sum(W2 * (1 - np.tanh(b1) ** 2) * W1)


# Using the finite difference method for dLIC / db11
def dL_ICdb1(t, y, W1, W2, b1, b2, epsilon, n):
    b1_plus, b1_minus = np.copy(b1), np.copy(b1)
    b1_plus[n] += epsilon
    b1_minus[n] -= epsilon

    L_plus = (sum(W2 * np.tanh(b1_plus) + b2 - 1)) ** 2 + (
        sum(W2 * (1 - np.tanh(b1_plus) ** 2) * W1)
    ) ** 2

    L_minus = (sum(W2 * np.tanh(b1_minus) + b2 - 1)) ** 2 + (
        sum(W2 * (1 - np.tanh(b1_minus) ** 2) * W1)
    ) ** 2
    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dLIC / db11
def dL_ICdb1_analytic(t, y, W1, W2, b1, b2):

    return 2 * W2[0] * (1 - np.tanh(b1[0]) ** 2) * sum(
        W2 * np.tanh(b1) + b2 - 1
    ) - 4 * W2[0] * (1 - np.tanh(b1[0]) ** 2) * np.tanh(b1[0]) * W1[0] * sum(
        W2 * (1 - np.tanh(b1) ** 2) * W1
    )

    # def dL_datadW2(t, y, W1, W2, b1, b2, epsilon):
    a = W1 * t + b1
    L_plus = (y - sum(((W2[0] + epsilon) * np.tanh(a)) + b2)) ** 2

    L_minus = (y - sum(((W2[0] - epsilon) * np.tanh(a)) + b2)) ** 2

    return (L_plus - L_minus) / (2 * epsilon)

    # def dL_datadW2_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    aj = W1[0] * t + b1
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * np.tanh(aj)


t, y = 1, 1
b1, b2 = [1.1, 1.1, 1.1], 1
W1 = np.array([1.1, 1.3, 1.2])
W2 = np.array([1, 1, 1])
n = 0

epsilon = 0.00001

FDMW1 = dL_datadW1(t, y, W1, W2, b1, b2, epsilon, n)
AnaW1 = dL_datadW1_analytic(t, y, W1, W2, b1, b2)
print(FDMW1)
print(AnaW1)
print(
    "The squared error between the two finite approximate and the analytical solution for dLdata/dW11 is:"
)
print((FDMW1 - AnaW1) ** 2 / FDMW1**2)
print()
FDMb1 = dL_datadb1(t, y, W1, W2, b1, b2, epsilon, n)
Anab1 = dL_datadb1_analytic(t, y, W1, W2, b1, b2)
print(FDMb1)
print(Anab1)
print(
    "The squared error between the two finite approximate and the analytical solution for dLdata/db11 is:"
)
print((FDMb1 - Anab1) ** 2 / FDMb1**2)
print()
FDMW1IC = dL_ICdW1(t, y, W1, W2, b1, b2, epsilon, n)
AnaW1IC = dL_ICdW1_analytic(t, y, W1, W2, b1, b2)
print(FDMW1IC)
print(AnaW1IC)
print(
    "The squared error between the two finite approximate and the analytical solution for dLIC/dW11 is:"
)
print((FDMW1IC - AnaW1IC) ** 2 / FDMW1IC**2)
print()
FDMb1IC = dL_ICdb1(t, y, W1, W2, b1, b2, epsilon, n)
Anab1IC = dL_ICdb1_analytic(t, y, W1, W2, b1, b2)
print(FDMb1IC)
print(Anab1IC)
print(
    "The squared error between the two finite approximate and the analytical solution for dLIC/db11 is:"
)
print((FDMb1IC - Anab1IC) ** 2 / FDMb1IC**2)
