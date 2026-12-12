import numpy as np


class AdamW:
    # plain SGD: w -= lr * grad. works, but it's jumpy and slow on transformers.
    #
    # adam keeps two running averages per weight:
    #   m = average gradient            (momentum, keeps us rolling the same way)
    #   v = average squared gradient    (how noisy this weight is -> smaller steps if noisy)
    # the "W" part is weight decay: pull weights a tiny bit towards 0 every step.

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.beta1, self.beta2

        for i, (p, g) in enumerate(self.params):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g

            # m and v start at 0, so early on they're too small. this fixes that
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)

            # no decay on biases / layernorm, only the real weight matrices
            if p.ndim >= 2:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads(params, max_norm=1.0):
    # if the gradient is huge, shrink it. stops one bad batch from wrecking everything
    total = float(np.sqrt(sum((g * g).sum() for _, g in params)))
    if total > max_norm:
        for _, g in params:
            g *= max_norm / total
    return total
