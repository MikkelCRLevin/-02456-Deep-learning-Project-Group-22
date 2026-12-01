import numpy as np
import matplotlib.pyplot as plt


def mu(x, t, alpha, L):
    return np.sin((np.pi * x) / L) * np.exp(-alpha * (np.pi / L) ** 2 * t)


L = 10
T = 20
res = 10
alpha = 1


tvals = np.linspace(0, T, res)
xvals = np.linspace(0, L / 2, 5)
mus = np.zeros((len(xvals), len(tvals)))
for x0 in range(len(xvals)):
    mus[x0] = mu(xvals[x0], tvals, alpha, L)

f1 = plt.figure()
for sp in range(len(xvals)):
    plt.plot(tvals, mus[sp, :])

plt.xlabel("Time", size=16)
plt.ylabel("u(x,t) (Temperature)", size=16)
plt.legend(
    [
        f"x={xvals[0]}",
        f"x={xvals[1]}",
        f"x={xvals[2]}",
        f"x={xvals[3]}",
        f"x={xvals[4]}",
    ],
    fontsize=16,
)
plt.yticks(size=16)
plt.xticks(size=16)
f1.set_figwidth(12)
f1.set_figheight(5)
plt.show()
f1.savefig("Plots/3.1_five_trajectories.pdf", bbox_inches="tight")
