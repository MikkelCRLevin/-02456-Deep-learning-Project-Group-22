
import numpy as np

# FINITE DIFFERENCES
def dL_physdW1(t, W1, W2, b1, b2, mu, k, epsilon, j):
    W1_plus, W1_minus = np.copy(W1), np.copy(W1)
    W1_plus[j] += epsilon
    W1_minus[j] -= epsilon

    a_plus = W1_plus * t + b1
    a_minus = W1_minus * t + b1

    L_plus = (sum(W2*(-2*np.tanh(a_plus)*(1-np.tanh(a_plus)**2))*W1_plus**2)+ mu*sum(W2*(1-np.tanh(a_plus)**2)*W1_plus)+ k*(sum(W2*np.tanh(a_plus))+ b2))**2
    L_minus = (sum(W2*(-2*np.tanh(a_minus)*(1-np.tanh(a_minus)**2))*W1_minus**2)+mu*sum(W2*(1-np.tanh(a_minus)**2)*W1_minus)+ k*(sum(W2*np.tanh(a_minus))+ b2))**2

    return (L_plus - L_minus) / (2 * epsilon)



# FINITE DIFFERENCES 
def dL_physdW2(t, W1, W2, b1, b2, mu, k, epsilon, j):
    W2_plus, W2_minus = np.copy(W2), np.copy(W2)
    W2_plus[j] += epsilon
    W2_minus[j] -= epsilon

    a = W1 * t + b1

    L_plus = (sum(W2_plus*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)+ mu*sum(W2_plus*(1-np.tanh(a)**2)*W1)+ k*(sum(W2_plus*np.tanh(a))+ b2))**2

    L_minus = (sum(W2_minus*(-2*np.tanh(a)*(1-np.tanh(a)**2))*W1**2)+ mu*sum(W2_minus*(1-np.tanh(a)**2)*W1)+ k*(sum(W2_minus*np.tanh(a))+ b2))**2

    return (L_plus - L_minus) / (2 * epsilon)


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



t = 4
b1, b2 = np.array([1.1, 1.1, 1.1]), 1
W1 = np.array([2.1, 1.3, 3.2])
W2 = np.array([1.0, 1.0, 1.0])
j = 2

epsilon = 10e-4

mu =50
k = 2000000000000000000


FDMW1phys = dL_physdW1(t, W1, W2, b1, b2, mu, k, epsilon, j)
AnaW1phys = dL_physdW1_analytic(t, W1, W2, b1, b2, mu, k, j)

print(FDMW1phys)
print(AnaW1phys)
print(
    "The squared error between the finite difference approximation and "
    "the analytical solution for dLphys/dW11 is:"
)
print((FDMW1phys - AnaW1phys)**2 / FDMW1phys**2)
print()


FDMW2phys = dL_physdW2(t, W1, W2, b1, b2, mu, k, epsilon, j)
AnaW2phys = dL_physdW2_analytic(t, W1, W2, b1, b2, mu, k, j)

print(FDMW2phys)
print(AnaW2phys)
print(
    "The squared error between the finite difference approximation and "
    "the analytical solution for dLphys/dW21 is:"
)
print((FDMW2phys - AnaW2phys)**2 / FDMW2phys**2)
print()
