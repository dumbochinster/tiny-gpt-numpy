# tiny-gpt-numpy

A small GPT (the same kind of model behind ChatGPT, just way way smaller) written from scratch in **pure NumPy**.

No PyTorch, no TensorFlow, no autograd. Every layer has a `forward()` and a hand-written `backward()`, and there's a test that checks all the gradients are actually right.

You give it a text file, it learns to write text that looks like it.

```
python data/download.py      # get tiny shakespeare
python train.py              # teach the model
python generate.py --prompt "ROMEO:"
```

## Results

Trained the default model (0.8M params) on Tiny Shakespeare for 1500 steps on my laptop CPU, about 13 minutes.

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 |
|---|---|---|---|---|---|---|
| val loss | 2.24 | 2.00 | 1.89 | 1.81 | 1.76 | 1.70 |

(random guessing would be ln(65) = 4.17)

`python generate.py --prompt "ROMEO:" --length 400 --seed 7`

```
ROMEO:
For that friends, what would long of well.

ISABELLA:
Metter, my swords, cannot to mught of yourself,
Dike preison my comby this boy.

DUTANIUS:
My life thy mound but hine live
With the heavil hath cannot state this to the not
And crown then that is lifes, and him
I heaven to true and his hand in the weonce,
That taken tell then their worservants to sin
In theirs with good and dispression!
```

Not Shakespeare, but it learned on its own that plays have NAMES IN CAPS, a colon, line breaks, and mostly real english words. It started out typing random characters. Training longer / a bigger model would get it further.

## The whole idea in one sentence

A GPT just **guesses the next character**. Over and over. That's it.

`"hell"` → model says `"o"` is most likely → now we have `"hello"` → guess again → ...

Everything below is just how it makes that guess.

## The pieces

Think of it like Lego. There are only a few kinds of bricks, and you stack them.

```
 text
  │
  ▼
 tokenizer          "hi" -> [8, 9]                        tokenizer.py
  │
  ▼
 token embedding    each number -> a vector (a list of numbers that means something)
 + position emb.    ...plus a vector that says WHERE in the sentence it is
  │
  ▼
 ┌─────────────────────────┐
 │  layernorm              │
 │  attention   (talk)     │  x N blocks                     model.py
 │  layernorm              │
 │  feed forward (think)   │
 └─────────────────────────┘
  │
  ▼
 layernorm + linear  vector -> one score for every possible next character
  │
  ▼
 softmax             scores -> probabilities that add up to 1
```

| piece | what it does, simply | file |
|---|---|---|
| **Tokenizer** | turns letters into numbers, because math doesn't work on letters | `tokenizer.py` |
| **Embedding** | a big table. row 5 = the vector for token 5 | `layers.py` |
| **Position embedding** | without it the model can't tell "dog bites man" from "man bites dog" | `layers.py` |
| **Attention** | tokens look at earlier tokens and grab the info they need. each token asks a question (query), every token holds up a label (key), good matches pass along their info (value) | `attention.py` |
| **Causal mask** | a token is only allowed to look *backwards*. otherwise during training it would just peek at the answer | `attention.py` |
| **Feed forward** | linear → ReLU → linear. each token "thinks" about what it just heard | `layers.py` |
| **LayerNorm** | keeps the numbers from getting too big or too small, makes training stable | `layers.py` |
| **Residual connection** | `x = x + layer(x)`. the layer only has to learn a small *change*, which is way easier, and lets you stack many blocks | `model.py` |
| **Softmax + cross entropy** | turns scores into probabilities and measures how wrong the guess was | `model.py` |

## How it learns

1. Take a chunk of text, e.g. `"hello"`
2. Inputs are `"hell"`, targets are `"ello"` (same thing moved one to the right). So at every spot the answer is "the next letter".
3. Run the model, get probabilities for the next letter at every spot.
4. **Loss** = how surprised the model was by the right answer. Big surprise = big loss.
5. **Backward pass**: work out, for every single weight, which way to nudge it to make the loss smaller. (This is the chain rule from calculus, done by hand for each layer.)
6. **AdamW** nudges all the weights a little bit. It remembers which way it's been going (momentum), so it doesn't zig-zag as much as plain gradient descent.
7. Repeat a few thousand times.

At the start the output is total garbage. After training it starts spelling real words, then it picks up the format (names in caps, line breaks, punctuation).

## Running it

You only need numpy.

```
pip install -r requirements.txt
python data/download.py
python train.py
```

Default model is about **0.8M parameters** (4 blocks, 4 heads, 128 dim, 64 characters of context). On my laptop CPU that's roughly 0.5 - 1 s per step, so the default 3000 steps takes a while. For a quick try:

```
python train.py --steps 500 --n_layer 2 --n_embd 64
```

It saves to `model.npz` every 250 steps and prints a little sample so you can watch it get better.

Then make it write:

```
python generate.py --prompt "ROMEO:" --length 500 --temperature 0.8
```

- `--temperature` lower = safer and more boring, higher = more creative and more nonsense
- `--top_k 10` only lets it pick from the 10 most likely next characters

You can train it on anything, just point `--data` at any `.txt` file.

## Checking the math

Writing backward passes by hand is really easy to mess up, so `test_grad.py` checks them.

For a bunch of random weights it nudges the weight up a tiny bit, then down a tiny bit, and measures how the loss changes. That gives the "true" gradient. Then it compares that to what `backward()` computed.

```
python test_grad.py
worst relative error: 1.69e-06
all good
```

## Files

```
tokenizer.py     text <-> numbers
layers.py        Linear, Embedding, LayerNorm, FeedForward (forward + backward)
attention.py     multi-head causal self-attention (forward + backward)
model.py         transformer block + the full GPT, loss, generate, save/load
optim.py         AdamW + gradient clipping
train.py         training loop
generate.py      load a trained model and make it write
test_grad.py     gradient check
data/download.py grabs the tiny shakespeare dataset
```

## Things I want to try next

- a BPE tokenizer so it predicts chunks of words instead of single letters
- port it to PyTorch and train on a GPU so it can be way bigger
- RoPE instead of learned position embeddings

## Credits

- Got the idea from Green Code's YouTube series where he builds a GPT from scratch in NumPy
- Andrej Karpathy's nanoGPT / makemore videos for explaining all of this really well
- Tiny Shakespeare dataset from [karpathy/char-rnn](https://github.com/karpathy/char-rnn)
- "Attention Is All You Need" (Vaswani et al., 2017)
