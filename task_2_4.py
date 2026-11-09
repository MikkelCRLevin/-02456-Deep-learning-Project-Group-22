# Import modules
import numpy as np

""" Create derivative functions """


# Using the finite difference method for dL / dW11
def dL_datadW1(t, y, W1, W2, b1, b2, epsilon):
    W1_plus, W1_minus = W1 + np.array([epsilon, 0, 0]), W1 - np.array([epsilon, 0, 0])
    a_plus, a_minus = W1_plus * t + b1, W1_minus * t + b1

    L_plus = (y - sum((W2 * np.tanh(a_plus) + b2))) ** 2

    L_minus = (y - sum((W2 * np.tanh(a_minus) + b2))) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dL / dW11
def dL_datadW1_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    aj = W1[0] * t + b1[0]
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * W2[0] * (1 - np.tanh(aj) ** 2) * t


# Using the finite difference method for dL / db11
def dL_datadb1(t, y, W1, W2, b1, b2, epsilon):
    b1_plus, b1_minus = b1 + np.array([epsilon, 0, 0]), b1 - np.array([epsilon, 0, 0])
    a_plus, a_minus = W1 * t + b1_plus, W1 * t + b1_minus

    L_plus = (y - sum((W2 * np.tanh(a_plus) + b2))) ** 2

    L_minus = (y - sum((W2 * np.tanh(a_minus) + b2))) ** 2

    return (L_plus - L_minus) / (2 * epsilon)


# Using the analytical derived derivative for dL / db11
def dL_datadb1_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    aj = W1[0] * t + b1[0]
    return -2 * (y - sum((W2 * np.tanh(a) + b2))) * W2[0] * (1 - np.tanh(aj) ** 2)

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
b1, b2 = [1, 1, 1], 1
W1 = np.array([1, 1, 1])
W2 = np.array([1, 1, 1])

epsilon = 0.00001

FDMW1 = dL_datadW1(t, y, W1, W2, b1, b2, epsilon)
AnaW1 = dL_datadW1_analytic(t, y, W1, W2, b1, b2)
print(FDMW1)
print(AnaW1)
print()
print(
    "The squared error between the two finite approximate and the analytical solution for dL/dW11 is:"
)
print((FDMW1 - AnaW1) ** 2 / FDMW1**2)
FDMb1 = dL_datadb1(t, y, W1, W2, b1, b2, epsilon)
Anab1 = dL_datadb1_analytic(t, y, W1, W2, b1, b2)
print(FDMb1)
print(Anab1)
print()
print(
    "The squared error between the two finite approximate and the analytical solution for dL/db11 is:"
)
print((FDMb1 - Anab1) ** 2 / FDMW1**2)
# print(dL_datadW2(t, y, W1, W2, b1, b2, epsilon))
# print(dL_datadW2_analytic(t, y, W1, W2, b1, b2))
