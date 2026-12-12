# checks that every backward() is correct.
#
# idea: nudge one weight up a tiny bit, nudge it down a tiny bit, see how the
# loss changes. that's the "real" gradient. it should match what backward() says.
#
# run with:  python test_grad.py   (or just `pytest`)

import numpy as np

import layers
from model import GPT
from tokenizer import CharTokenizer

layers.DTYPE = np.float64  # float32 isn't precise enough for this


def test_gradients():
    np.random.seed(0)
    model = GPT(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=2)
    x = np.random.randint(0, 11, size=(3, 8))
    y = np.random.randint(0, 11, size=(3, 8))

    model.forward(x, y)
    model.backward()

    eps = 1e-5
    worst = 0.0
    for p, g in model.parameters():
        for _ in range(5):  # a few random spots in every weight
            i = tuple(np.random.randint(s) for s in p.shape)
            old = p[i]

            p[i] = old + eps
            _, loss_plus = model.forward(x, y)
            p[i] = old - eps
            _, loss_minus = model.forward(x, y)
            p[i] = old

            numeric = (loss_plus - loss_minus) / (2 * eps)
            err = abs(numeric - g[i]) / max(abs(numeric) + abs(g[i]), 1e-6)
            worst = max(worst, err)

    print(f"worst relative error: {worst:.2e}")
    assert worst < 1e-3


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"


if __name__ == "__main__":
    test_gradients()
    test_tokenizer_roundtrip()
    print("all good")
