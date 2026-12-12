import json

import numpy as np

from attention import CausalSelfAttention
from layers import Embedding, FeedForward, LayerNorm, Linear, softmax
from tokenizer import CharTokenizer


class Block:
    # one transformer block:
    #   attention    -> tokens talk to each other
    #   feed forward -> each token thinks about what it heard
    # layernorm goes before each one, and the "x + ..." is the residual connection
    def __init__(self, dim, n_head):
        self.ln1 = LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_head)
        self.ln2 = LayerNorm(dim)
        self.ffn = FeedForward(dim)
        self.params = self.ln1.params + self.attn.params + self.ln2.params + self.ffn.params

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, dx):
        # because of the residual, gradient goes BOTH straight through and through the layer
        dx = dx + self.ln2.backward(self.ffn.backward(dx))
        dx = dx + self.ln1.backward(self.attn.backward(dx))
        return dx


class GPT:
    def __init__(self, vocab_size, block_size=64, n_embd=128, n_head=4, n_layer=4):
        self.config = dict(vocab_size=vocab_size, block_size=block_size,
                           n_embd=n_embd, n_head=n_head, n_layer=n_layer)
        self.block_size = block_size

        self.tok_emb = Embedding(vocab_size, n_embd)  # what the token is
        self.pos_emb = Embedding(block_size, n_embd)  # where the token is
        self.blocks = [Block(n_embd, n_head) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size)  # vector -> one score per token in the vocab

    def parameters(self):
        params = self.tok_emb.params + self.pos_emb.params
        for block in self.blocks:
            params += block.params
        params += self.ln_f.params + self.head.params
        return params

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, f"got {T} tokens but block_size is {self.block_size}"

        x = self.tok_emb.forward(idx) + self.pos_emb.forward(np.arange(T))
        for block in self.blocks:
            x = block.forward(x)
        x = self.ln_f.forward(x)
        logits = self.head.forward(x)  # (B, T, vocab_size)

        if targets is None:
            return logits, None

        # cross entropy = how surprised was the model by the right answer.
        # perfect model -> loss 0. random guessing -> loss log(vocab_size)
        probs = softmax(logits)
        flat = probs.reshape(B * T, -1)
        p_correct = flat[np.arange(B * T), targets.reshape(-1)]
        loss = -np.mean(np.log(p_correct + 1e-12))

        self.probs, self.targets = probs, targets
        return logits, float(loss)

    def backward(self):
        # softmax + cross entropy together have a really simple gradient: probs - one_hot
        B, T, V = self.probs.shape
        dlogits = self.probs.reshape(B * T, V).copy()
        dlogits[np.arange(B * T), self.targets.reshape(-1)] -= 1
        dlogits = dlogits.reshape(B, T, V) / (B * T)

        dx = self.head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.tok_emb.backward(dx)
        self.pos_emb.backward(dx.sum(axis=0))  # same positions for every batch row

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        # predict the next token, stick it on the end, repeat. that's all "talking" is.
        idx = list(idx)
        for _ in range(max_new_tokens):
            context = np.array([idx[-self.block_size:]])
            logits, _ = self.forward(context)
            logits = logits[0, -1].astype(np.float64) / temperature

            if top_k is not None:
                # only keep the k most likely tokens, cuts out the really weird picks
                cutoff = np.sort(logits)[-top_k]
                logits = np.where(logits < cutoff, -1e9, logits)

            probs = softmax(logits)
            idx.append(int(np.random.choice(len(probs), p=probs)))
        return idx

    def save(self, path, tokenizer):
        meta = json.dumps({"config": self.config, "chars": tokenizer.chars})
        weights = {f"p{i}": p for i, (p, _) in enumerate(self.parameters())}
        np.savez(path, meta=np.array(meta), **weights)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        model = cls(**meta["config"])
        for i, (p, _) in enumerate(model.parameters()):
            p[...] = data[f"p{i}"]
        return model, CharTokenizer(meta["chars"])
