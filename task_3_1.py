import numpy as np
import matplotlib.pyplot as plt

""" 1D heat equation """

# Parameters initializiation
L_list = np.linspace(1, 5)
alpha = 1

# Creating a function to create datapoints for the analytical solution
def HeatEquation(t, x, p):
    L, alpha = p
    return np.sin(np.pi * x/L) * np.exp(-alpha*(np.pi/L)**2*t)


# Creating the 10 datapoints
t_ini = 0  # Start time
t_end = 0.5  # End time
n = 10  # Number of timepoints
t = np.linspace(t_ini, t_end, n)
x = HeatEquation(t, p)

# Creating "The true solution" uisng 1000 datapoints
ttrue = np.linspace(t_ini, t_end, 1000)
xtrue = HeatEquation(ttrue, p)

print(x)

plt.plot(ttrue, xtrue, label="True solution")
plt.plot(t, x, "o", label="Training points")
plt.xlabel("Time")
plt.ylabel("Mass displacement")
plt.legend()
plt.show()



