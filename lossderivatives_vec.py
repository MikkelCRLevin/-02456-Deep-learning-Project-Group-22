import torch

def grads_data(t, y, W1, W2, b1, b2):
    a = W1 * t + b1  # (N,H)
    th = torch.tanh(a)
    s2 = 1 - th**2
    r = (y - ((W2 * th).sum(-1) + b2))[:, None]  # (N,1) 
    n = t.shape[0]
    gW1 = (-2 * r * W2 * s2 * t).sum(0) / n
    gW2 = (-2 * r * th).sum(0) / n
    gb1 = (-2 * r * W2 * s2).sum(0) / n
    gb2 = (-2 * r).sum(0) / n
    return gW1, gW2, gb1, gb2


def grads_phys(t, W1, W2, b1, b2, m, mu, k):
    a = W1 * t + b1  # (C,H)
    th = torch.tanh(a)
    s2 = 1 - th**2
    res = (W2 * (-2 * th * s2) * W1**2 + mu / m * W2 * s2 * W1 + k / m * W2 * th).sum(
        -1
    ) + k / m * b2
    res = res[:, None]  # (C,1)
    c = t.shape[0]
    d_W1 = (
        -2 * W2 * W1**2 * s2**2 * t
        + 4 * W2 * W1**2 * th**2 * s2 * t
        - 4 * W1 * W2 * th * s2
        + mu / m * (-2 * W2 * W1 * th * s2 * t + W2 * s2)
        + k / m * W2 * s2 * t
    )
    d_b1 = (
        2 * W2 * W1**2 * s2 * (2 * th**2 - s2)
        + mu / m * W2 * W1 * (-2 * s2 * th)
        + k / m * W2 * s2
    )
    d_W2 = -2 * W1**2 * th * s2 + mu / m * s2 * W1 + k / m * th
    gW1 = (2 * res * d_W1).sum(0) / c
    gW2 = (2 * res * d_W2).sum(0) / c
    gb1 = (2 * res * d_b1).sum(0) / c
    gb2 = (2 * res * (k / m)).sum(0) / c
    return gW1, gW2, gb1, gb2


def grads_ic(W1, W2, b1, b2):
    th = torch.tanh(b1)
    s2 = 1 - th**2
    e0 = (W2 * th).sum() + b2 - 1  # NN(0) - 1
    d0 = (W2 * s2 * W1).sum()  # NN'(0)
    gW1 = 2 * d0 * W2 * s2
    gW2 = 2 * (e0 * th + d0 * s2 * W1)
    gb1 = 2 * e0 * W2 * s2 - 4 * d0 * W2 * s2 * th * W1
    gb2 = 2 * e0
    return gW1, gW2, gb1, gb2

