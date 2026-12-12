import argparse

import numpy as np

from model import GPT


def main():
    parser = argparse.ArgumentParser(description="make a trained model write some text")
    parser.add_argument("--model", default="model.npz")
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--length", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    model, tok = GPT.load(args.model)

    ids = tok.encode(args.prompt)
    if not ids:
        ids = [0]  # model needs at least one token to start from

    out = model.generate(ids, args.length, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out))


if __name__ == "__main__":
    main()
