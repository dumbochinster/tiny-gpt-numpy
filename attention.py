import numpy as np

from layers import Layer, Linear, softmax


class CausalSelfAttention(Layer):
    # the part where tokens "talk" to each other.
    #
    # every token makes 3 vectors:
    #   query = what am I looking for?
    #   key   = what do I have?
    #   value = what do I actually pass along?
    # query . key = how well two tokens match. softmax turns the
    # scores into weights, then we take a weighted sum of the values.
    #
    # "multi head" = do this a few times in parallel with smaller vectors,
    # so each head can look for something different.

    def __init__(self, dim, n_head):
        super().__init__()
        assert dim % n_head == 0, "n_embd has to be divisible by n_head"
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.qkv = Linear(dim, 3 * dim)  # q, k and v in one matmul
        self.proj = Linear(dim, dim)
        self.params = self.qkv.params + self.proj.params

    def split_heads(self, t):
        B, T, _ = t.shape
        return t.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

    def merge_heads(self, t):
        B, H, T, D = t.shape
        return t.transpose(0, 2, 1, 3).reshape(B, T, H * D)

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = np.split(self.qkv.forward(x), 3, axis=-1)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)  # (B, H, T, D)

        self.scale = 1.0 / np.sqrt(self.head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale  # (B, H, T, T)

        # causal mask: token t only gets to look at tokens 0..t.
        # otherwise it could just peek at the next word during training = cheating
        mask = np.tril(np.ones((T, T), dtype=bool))
        scores = np.where(mask, scores, -1e9)
        att = softmax(scores)

        out = self.merge_heads(att @ v)

        self.q, self.k, self.v, self.att = q, k, v, att
        return self.proj.forward(out)

    def backward(self, dy):
        q, k, v, att = self.q, self.k, self.v, self.att

        dout = self.split_heads(self.proj.backward(dy))

        # out = att @ v
        datt = dout @ v.transpose(0, 1, 3, 2)
        dv = att.transpose(0, 1, 3, 2) @ dout

        # softmax backward. masked spots have att = 0 so they get 0 grad, nice
        dscores = att * (datt - (datt * att).sum(axis=-1, keepdims=True))
        dscores = dscores * self.scale

        # scores = q @ k^T
        dq = dscores @ k
        dk = dscores.transpose(0, 1, 3, 2) @ q

        dqkv = np.concatenate(
            [self.merge_heads(dq), self.merge_heads(dk), self.merge_heads(dv)], axis=-1
        )
        return self.qkv.backward(dqkv)
