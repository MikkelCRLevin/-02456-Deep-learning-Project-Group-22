# import relevant packages
import numpy as np
import matplotlib.pyplot as plt

# Parameters initializiation
m = 1
mu = 5
k = 500
delta = mu / (2 * m)
omega0 = np.sqrt(k)
omega = np.sqrt(omega0**2 - delta**2)

p = [delta, omega]


# Creating a function to create datapoints for the analytical solution
def closedHarmonicSolution(t, p):
    delta, omega = p

    phi = np.arctan(-delta / omega)
    A = 1 / (2 * np.cos(phi))

    return np.exp(-delta * t) * (2 * A * np.cos(phi + omega * t))


# Creating the 10 datapoints
t_ini = 0  # Start time
t_end = 0.5  # End time
n = 10  # Number of timepoints
t = np.linspace(t_ini, t_end, n)
x = closedHarmonicSolution(t, p)

# Creating "The true solution" uisng 1000 datapoints
ttrue = np.linspace(t_ini, t_end, 1000)
xtrue = closedHarmonicSolution(ttrue, p)

fig = plt.figure()
plt.plot(ttrue, xtrue, label="True solution")
plt.plot(t, x, "o", label="Training points")
plt.xlabel("Time", size=16)
plt.ylabel("Mass displacement", size=16)
plt.legend(fontsize=16)
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.show()


fig.savefig("Plots/dampedHarmonicOscillator.pdf", bbox_inches="tight")
