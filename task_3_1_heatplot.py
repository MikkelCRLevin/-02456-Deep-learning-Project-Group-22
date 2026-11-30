import numpy as np
import matplotlib.pyplot as plt

"""1D heat equation """

# Parameters initializiation
L = 10
alpha = 1
p = [L, alpha]


""" Closed form solution """


def closed1DHeatEquation(x, t, p):
    L, alpha = p

    return np.sin(np.pi * x / L) * np.exp(-alpha * (np.pi / L) ** 2 * t)


"""Creating data points"""
t_ini = 0  # Start time
t_end = 10  # End time
n = 500  # Number of timepoints
t = np.linspace(t_ini, t_end, n)
trajec = 1000
x = np.linspace(0, L, trajec)

u = np.zeros([trajec, n])

for i in range(trajec):
    u[i, :] = closed1DHeatEquation(x[i], t, p)

fig, ax = plt.subplots()

c = ax.pcolormesh(
    t,
    x,
    u,
    cmap="RdBu",
)

ax.axis([t.min(), t.max(), x.min(), x.max()])

cbar = plt.colorbar(c, ax=ax)
cbar.ax.tick_params(labelsize=16)
cbar.set_label("u(x,t) (Temperature)", loc="center", fontsize=16)
plt.xlabel("Time", size=16)
plt.ylabel("Length", size=16)
plt.yticks(size=16)
plt.xticks(size=16)
fig.set_figwidth(12)
fig.set_figheight(5)
plt.show()

fig.savefig("Plots/Heatmap1DHeatequation.pdf", bbox_inches="tight")
