import torch

"""dL_dW1"""


def dL_datadW1(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2 * (
        (y - (torch.sum(W2 * torch.tanh(a)) + b2)) * W2 * (1 - torch.tanh(a) ** 2) * t
    )


def dL_PhysdW1(t, W1, W2, b1, b2, p):
    m, mu, k = p
    a = W1 * t + b1

    term1 = sum(W2 * (-2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2)) * W1**2)
    term2 = mu * torch.sum(W2 * (1 - torch.tanh(a) ** 2) * W1)
    term3 = k * torch.sum(W2 * torch.tanh(a)) + k * b2
    total1 = term1 + term2 + term3
    term12 = (
        -2 * W2 * W1**2 * (1 - torch.tanh(a) ** 2) ** 2 * t
        + 4 * W2 * W1**2 * torch.tanh(a) ** 2 * (1 - torch.tanh(a) ** 2) * t
        - 4 * W1 * W2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2)
    )
    term22 = mu * (
        -2 * W2 * W1 * torch.tanh(a) * (1 - torch.tanh(a) ** 2) * t
        + W2 * (1 - torch.tanh(a) ** 2)
    )
    term32 = k * (W2 * (1 - torch.tanh(a) ** 2) * t)

    total2 = term12 + term22 + term32
    return 2 * total1 * total2


# Using the analytical derived derivative for dLIC / dW1n
def dL_ICdW1(W1, W2, b1):
    return (
        2
        * torch.sum(W2 * (1 - torch.tanh(b1) ** 2) * W1)
        * W2
        * (1 - torch.tanh(b1) ** 2)
    )


""" dL_db1"""


def dL_datadb1(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2 * ((y - (sum(W2 * torch.tanh(a)) + b2)) * W2 * (1 - torch.tanh(a) ** 2))


def dL_Physdb1(t, W1, W2, b1, b2, p):
    m, mu, k = p
    a = W1 * t + b1
    return 2 * (
        (
            torch.sum(
                W2 * (-2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2)) * W1**2
                + mu / m * W2 * (1 - torch.tanh(a) ** 2) * W1
                + k / m * (W2 * torch.tanh(a))
            )
            + k / m * b2
        )
        * (
            (
                2
                * W2
                * W1**2
                * (1 - torch.tanh(a) ** 2)
                * (2 * torch.tanh(a) ** 2 - (1 - torch.tanh(a) ** 2))
            )
            + mu / m * W2 * W1 * (-2 * (1 - torch.tanh(a) ** 2) * torch.tanh(a))
            + k / m * W2 * (1 - torch.tanh(a) ** 2)
        )
    )


def dL_ICdb1(W1, W2, b1, b2):
    return (
        2 * (sum(W2 * torch.tanh(b1)) + b2 - 1) * W2 * (1 - torch.tanh(b1) ** 2)
        - 4
        * sum(W2 * (1 - torch.tanh(b1) ** 2) * W1)
        * W2
        * (1 - torch.tanh(b1) ** 2)
        * torch.tanh(b1)
        * W1
    )


"""dL_dW2"""


def dL_datadW2(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2 * ((y - (torch.sum(W2 * torch.tanh(a)) + b2)) * torch.tanh(a))


def dL_PhysdW2(t, W1, W2, b1, b2, p):
    m, mu, k = p
    a = W1 * t + b1
    return 2 * (
        (
            torch.sum(
                W2 * (-2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2)) * W1**2
                + mu / m * W2 * (1 - torch.tanh(a) ** 2) * W1
                + k / m * (W2 * torch.tanh(a))
            )
            + k / m * b2
        )
        * (
            (-2 * W1**2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2))
            + mu / m * ((1 - torch.tanh(a) ** 2) * W1)
            + k / m * torch.tanh(a)
        )
    )


def dL_ICdW2(W1, W2, b1, b2):
    return 2 * (
        (torch.sum(W2 * torch.tanh(b1)) + b2 - 1) * torch.tanh(b1)
        + (
            torch.sum(W2 * (1 - torch.tanh(b1) ** 2) * W1)
            * (1 - torch.tanh(b1) ** 2)
            * W1
        )
    )


"""dL_db2"""


def dL_datadb2(t, y, W1, W2, b1, b2):
    a = W1 * t + b1
    return -2 * ((y - (sum(W2 * torch.tanh(a)) + b2)))


def dL_Physdb2(t, W1, W2, b1, b2, p):
    m, mu, k = p
    a = W1 * t + b1
    return 2 * (
        (
            torch.sum(
                W2 * (-2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2)) * W1**2
                + mu / m * W2 * (1 - torch.tanh(a) ** 2) * W1
                + k / m * (W2 * torch.tanh(a))
            )
            + k / m * b2
        )
        * k
        / m
    )


def dL_ICdb2(W2, b1, b2):
    return 2 * (sum(W2 * torch.tanh(b1)) + b2 - 1)
