# Import modules
import numpy as np

# Create derivative functions
def dL_datadW1(t, y, W1, W2, b1, b2, epsilon):
    W1_plus, W1_minus = W1 + epsilon, W1 - epsilon
    a_plus, a_minus = W1_plus * t + b1, W1_minus * t + b1

    L_plus = (y - (W2 * np.tanh(a_plus) + b2))**2

    L_minus = (y - (W2 * np.tanh(a_minus) + b2))**2

    return (L_plus - L_minus)/(2*epsilon)

def dL_datadW1_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2*(y - (W2 * np.tanh(a) + b2)) * W2 * (1 - np.tanh(a)**2) * t

def dL_datadW2(t, y, W1, W2, b1, b2, epsilon):
    a = W1 * t + b1
    L_plus = (y - ((W2 + epsilon) * np.tanh(a) + b2))**2

    L_minus = (y - ((W2 - epsilon) * np.tanh(a) + b2))**2

    return (L_plus - L_minus)/(2*epsilon)

def dL_datadW2_analytic(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2*(y - (W2 * np.tanh(a) + b2)) * np.tanh(a)


t, y = 1, 1
W1, W2, b1, b2 = 1, 1, 1, 1
epsilon = 0.00001

print(epsilon)
print(dL_datadW1(t, y, W1, W2, b1, b2, epsilon))
print(dL_datadW1_analytic(t, y, W1, W2, b1, b2))
print(dL_datadW2(t, y, W1, W2, b1, b2, epsilon))
print(dL_datadW2_analytic(t, y, W1, W2, b1, b2))



