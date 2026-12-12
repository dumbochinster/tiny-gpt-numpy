import argparse
import math
import time

import numpy as np

from model import GPT
from optim import AdamW, clip_grads
from tokenizer import CharTokenizer


def get_batch(data, block_size, batch_size):
    # grab random chunks of text. the target is the same chunk moved one step right,
    # so at every position the answer is "the next character"
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


def estimate_loss(model, data, block_size, batch_size, n_batches=10):
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size)
        _, loss = model.forward(x, y)
        losses.append(loss)
    return sum(losses) / len(losses)


def get_lr(step, total_steps, max_lr, warmup=100):
    # warm up for a bit, then slowly turn the learning rate down
    if step < warmup:
        return max_lr * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    parser = argparse.ArgumentParser(description="train a tiny GPT on a text file")
    parser.add_argument("--data", default="data/input.txt")
    parser.add_argument("--out", default="model.npz")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    np.random.seed(args.seed)

    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    tok = CharTokenizer.from_text(text)
    data = np.array(tok.encode(text))

    # 90% to learn from, 10% to check we're not just memorizing
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"{len(text):,} characters, {tok.vocab_size} unique")

    model = GPT(tok.vocab_size, args.block_size, args.n_embd, args.n_head, args.n_layer)
    params = model.parameters()
    print(f"model has {sum(p.size for p, _ in params):,} parameters")

    opt = AdamW(params, lr=args.lr)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.lr = get_lr(step, args.steps, args.lr)

        x, y = get_batch(train_data, args.block_size, args.batch_size)
        _, loss = model.forward(x, y)
        model.backward()
        clip_grads(params, 1.0)
        opt.step()

        if step % 50 == 0:
            ms = (time.time() - t0) / 50 * 1000
            print(f"step {step:5d} | loss {loss:.4f} | lr {opt.lr:.2e} | {ms:.0f} ms/step")
            t0 = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = estimate_loss(model, val_data, args.block_size, args.batch_size)
            print(f"---- step {step} | val loss {val_loss:.4f} | saving to {args.out}")
            model.save(args.out, tok)

            sample = model.generate(tok.encode("\n"), 200, temperature=0.8)
            print(tok.decode(sample))
            print("----")
            t0 = time.time()


if __name__ == "__main__":
    main()
