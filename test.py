import numpy as np

x = np.array([1, 2, 3, 4])
W_1 = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
a = W_1 @ x
z = np.tanh(a)
W_2 = np.array([[1, 2, 3]])
y = W_2 @ z

dydz = W_2
dzda = np.diag(1 - np.tanh(a) ** 2)
dadx = W_1

dydx = dydz @ dzda @ dadx
print(dydx)

##### Something is wrong here #####
dyxda = W_2 @ np.diag(-2 * np.tanh(a) * (1 - np.tanh(a) ** 2)) @ W_1

dydxx = dyxda @ dadx
print(dyxda, dadx, dydxx)











