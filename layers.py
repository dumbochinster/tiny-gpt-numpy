import numpy as np

# float32 is faster for training. the gradient test switches this to float64
DTYPE = np.float32


def randn(*shape, std=0.02):
    return np.random.randn(*shape) * std


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)  # stops exp() from blowing up
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class Layer:
    # every layer keeps a list of (weight, grad) pairs.
    # backward() writes into the grad arrays, the optimizer reads them.
    def __init__(self):
        self.params = []

    def add_param(self, value):
        value = value.astype(DTYPE)
        grad = np.zeros_like(value)
        self.params.append((value, grad))
        return value, grad


class Linear(Layer):
    # y = x @ W + b, that's it
    def __init__(self, n_in, n_out):
        super().__init__()
        self.W, self.dW = self.add_param(randn(n_in, n_out))
        self.b, self.db = self.add_param(np.zeros(n_out))

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        x2d = self.x.reshape(-1, self.x.shape[-1])
        dy2d = dy.reshape(-1, dy.shape[-1])
        self.dW[...] = x2d.T @ dy2d
        self.db[...] = dy2d.sum(axis=0)
        return dy @ self.W.T


class Embedding(Layer):
    # a big table. row i = the vector for token i
    def __init__(self, n_rows, dim):
        super().__init__()
        self.W, self.dW = self.add_param(randn(n_rows, dim))

    def forward(self, idx):
        self.idx = idx
        return self.W[idx]

    def backward(self, dy):
        # same token can show up many times, so the grads have to be added up
        self.dW[...] = 0
        np.add.at(self.dW, self.idx, dy)


class LayerNorm(Layer):
    # makes every vector have mean 0 and std 1, then lets the model
    # rescale it (gamma) and shift it (beta). keeps training stable.
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma, self.dgamma = self.add_param(np.ones(dim))
        self.beta, self.dbeta = self.add_param(np.zeros(dim))

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.rstd = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (x - mean) * self.rstd
        return self.gamma * self.xhat + self.beta

    def backward(self, dy):
        n = dy.shape[-1]
        self.dgamma[...] = (dy * self.xhat).reshape(-1, n).sum(axis=0)
        self.dbeta[...] = dy.reshape(-1, n).sum(axis=0)

        # looks scary, it's just the chain rule going through mean and variance
        dxhat = dy * self.gamma
        dx = (n * dxhat
              - dxhat.sum(axis=-1, keepdims=True)
              - self.xhat * (dxhat * self.xhat).sum(axis=-1, keepdims=True))
        return dx * self.rstd / n


class FeedForward(Layer):
    # linear -> relu -> linear. the hidden layer is 4x wider, like in GPT-2
    def __init__(self, dim):
        super().__init__()
        self.fc1 = Linear(dim, 4 * dim)
        self.fc2 = Linear(4 * dim, dim)
        self.params = self.fc1.params + self.fc2.params

    def forward(self, x):
        self.h = self.fc1.forward(x)
        return self.fc2.forward(np.maximum(self.h, 0))

    def backward(self, dy):
        dh = self.fc2.backward(dy)
        dh = dh * (self.h > 0)  # relu lets gradient through only where it was positive
        return self.fc1.backward(dh)
