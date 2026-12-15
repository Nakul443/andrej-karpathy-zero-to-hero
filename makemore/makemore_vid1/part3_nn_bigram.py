"""
PART 3: Neural network bigram model
Video: TODO(user): timestamp link
Builds on: part2_nll_loss.py
New in this part: TODO
Deliberately NOT done (and why): TODO
Setup code (names, stoi/itos, N) is repeated from part 1 on purpose, so this file runs on its own.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

# Goal: build the bigram character-level model again, but with a neural network instead of a count table.
#
#   input:  one character (the current one)
#   output: a probability for every possible next character
#
# Training idea: tune the weights so the correct next character gets a HIGH probability (= low loss).
#
# Flow of this file:
#   1. build the training set (xs, ys)
#   2. one-hot encode the inputs (xenc)
#   3. create the weights W (random numbers to start with)
#   4. forward pass: xenc -> logits -> counts -> probs
#   5. loss: how much probability did the net give to the CORRECT characters?
#   6. backward pass: find how the loss changes when each weight changes (gradients)
#   7. update: nudge W a little so the loss goes down
#   8. repeat steps 4-7 in a loop (gradient descent), with a small penalty on W
#   9. sample names from the trained network


# ----------------------------------------------------------------------------------------------------------------------
# 0. Load the data and build the vocabulary
# ----------------------------------------------------------------------------------------------------------------------

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()  # one name per list entry

chars = sorted(list(set("".join(words))))  # all unique characters: a..z
stoi = {
    s: i + 1 for i, s in enumerate(chars)
}  # string -> integer: 'a' -> 1, 'b' -> 2, ...
stoi["."] = 0  # '.' marks the start and end of a name
itos = {
    i: s for s, i in stoi.items()
}  # integer -> string (reverse lookup): 1 -> 'a', ...
num_chars = len(stoi)  # 27 = 26 letters + '.'


# ----------------------------------------------------------------------------------------------------------------------
# 1. Create the training set of bigrams (x, y)
# ----------------------------------------------------------------------------------------------------------------------

"""
xs = the input: the current character (as an integer)
ys = the label: the character that really came next (as an integer)

Position k in both lists is one training example:
"given xs[k], the correct next character is ys[k]".

Example with the name "emma":
    chs = ['.', 'e', 'm', 'm', 'a', '.']

    pair     xs    ys
    . -> e    0     5
    e -> m    5    13
    m -> m   13    13
    m -> a   13     1
    a -> .    1     0

    xs = [0, 5, 13, 13, 1]
    ys = [5, 13, 13, 1, 0]      (ys is just xs shifted by one)

The counting model did N[ix1, ix2] += 1 here.
Now we keep every single example, so the network can learn from them.
"""

xs = []
ys = []

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])

# turn the Python lists into PyTorch tensors, because the network works on tensors
xs = torch.tensor(xs)
ys = torch.tensor(ys)

num_examples = xs.nelement()  # total number of bigrams
print("number of examples:", num_examples)  # 228,146 for the full names.txt


# ----------------------------------------------------------------------------------------------------------------------
# 2. One-hot encoding
# ----------------------------------------------------------------------------------------------------------------------

"""
the challenge is how to feed these inputs into the neural network

A network does math on numbers, so we can't just feed in the integer 13.
(It would wrongly look like 'm' is "bigger" than 'e'.)

One-hot encoding turns an integer into a vector of 27 numbers:
all zeros, except a 1 at that character's position.

    5  ->  [0, 0, 0, 0, 0, 1, 0, 0, ..., 0]     (1 at position 5)

xenc has one row per training example, so row k is the encoded version of xs[k].
"""

# .float() because one_hot gives integers, but the weights W are floats.
xenc = F.one_hot(xs, num_classes=num_chars).float()  # shape: (num_examples, 27)
print("xenc shape:", xenc.shape)
print("xenc row 3:", xenc[3])  # a single row: all zeros except one 1


# ----------------------------------------------------------------------------------------------------------------------
# 3. Weights
# ----------------------------------------------------------------------------------------------------------------------

"""
W is 27 neurons. Each neuron takes 27 inputs, so W is a 27 x 27 grid of random numbers.
Column j of W is the neuron for next-character j.
These are the numbers training will adjust (like the weights in micrograd).
"""

# the seed makes the random numbers the same on every run
g = torch.Generator().manual_seed(2147483647)

# requires_grad=True tells PyTorch to keep track of every operation that uses W,
# so that loss.backward() can later work out the gradient for each number in W (like micrograd's graph)
W = torch.randn((num_chars, num_chars), generator=g, requires_grad=True)
print("W shape:", W.shape)


# ----------------------------------------------------------------------------------------------------------------------
# 4. Forward pass: xenc -> logits -> counts -> probs
# ----------------------------------------------------------------------------------------------------------------------

"""
Matrix multiplication:
    xenc (num_examples, 27) @ W (27, 27)  ->  logits (num_examples, 27)

logits[i, j] = dot product of input i with neuron j.
In words: "how strongly does neuron j (next char = j) fire on input example i?"
Each example gets 27 scores, one for every possible next character.

The logits are raw scores, NOT probabilities yet (they can be negative and don't sum to 1).
"""

logits = xenc @ W
print("logits shape:", logits.shape)

"""
Key insight:
xenc is one-hot (a single 1 per row), so the dot product just picks out one row of W:
    xenc[k] @ W  ==  W[xs[k]]
So the network is really doing a lookup: "current char is 'e', so take row 5 of W".
It is the same idea as P[ix] in the counting model.
The difference: W starts random and will be LEARNED, not counted.
"""

"""
We read the logits as "log counts". No log is calculated anywhere.
We apply exp() to turn them into counts, then normalize to get probabilities:

    logits -> exp -> counts (positive) -> normalize -> probs (each row sums to 1)
"""

# the two lines below are called softmax

# exp makes every number positive:
#   negative -> a number between 0 and 1,  zero -> 1,  positive -> a number bigger than 1
counts = logits.exp()  # like the N matrix in part 1, but made of floats

# divide each row by its own total, so every row sums to 1 (same as P in part 1)
# sum(1, keepdim=True) adds up the 27 numbers across each row, giving one total per row
probs = counts / counts.sum(1, keepdim=True)

# probs is the network's prediction: for every training example,
# how likely it thinks each of the 27 characters is to come next.
print("probs shape:", probs.shape)  # (num_examples, 27)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Loss (negative log likelihood)
# ----------------------------------------------------------------------------------------------------------------------

# 5a. By hand, one example at a time (first 5 examples = the name "emma"), so you can see each step.
#
# It is the same recipe as part 2: look up the probability, log it, flip the sign, average.
# The only difference is that the probability now comes from the network (probs) instead of the count table (P).
# (the printed tensors show "grad_fn" because W is being tracked, this is normal)

nlls = torch.zeros(5)
for i in range(5):
    # i-th bigram:
    x = int(xs[i].item())  # input character index
    y = int(ys[i].item())  # label character index
    print("--------")
    print(f"bigram example {i + 1}: {itos[x]}{itos[y]} (indexes {x},{y})")
    print("input to the neural net:", x)
    print("output probabilities from the neural net:", probs[i])
    print("label (actual next character):", y)
    p = probs[
        i, y
    ]  # out of the 27 probabilities, pick the one given to the correct character
    print("probability assigned by the net to the correct character:", p.item())
    logp = torch.log(p)
    print("log likelihood:", logp.item())
    nll = -logp
    print("negative log likelihood:", nll.item())
    nlls[i] = nll

print("==========")
print("average negative log likelihood, i.e. loss =", nlls.mean().item())

# 5b. The same thing in one line, with no loop.
"""
probs[0, 5]:
    row 0 is the first example (. -> e), and column 5 is 'e', the correct answer.
    So this is "the probability the network gave to the right next character for example 0".

probs[torch.arange(5), ys[:5]]:
    does the same for all 5 examples at once.
    torch.arange(5) is [0, 1, 2, 3, 4], the row numbers.
    ys[:5] is [5, 13, 13, 1, 0], the column numbers (the correct characters).

    PyTorch pairs them up:
        row 0, column 5
        row 1, column 13
        row 2, column 13
        row 3, column 1
        row 4, column 0

    So we get 5 numbers: the probability given to the correct character in each row.
    This is the same as the "p = probs[i, y]" line in the loop above, without the loop.
"""

correct_probs = probs[torch.arange(5), ys[:5]]
print("probabilities of the correct characters:", correct_probs)
print("average log likelihood:", correct_probs.log().mean().item())  # log, then average
print(
    "loss (average negative log likelihood):", -correct_probs.log().mean().item()
)  # flip the sign
# the last number should match the loss printed by the loop in 5a

# 5c. The real loss: the same one-liner, but over ALL examples (this is what we will train on).
#
# Note: torch.arange(5) only covers 5 rows, but ys has num_examples entries,
# so for the whole dataset we need torch.arange(num_examples).
loss = -probs[torch.arange(num_examples), ys].log().mean()
print("loss on the full dataset:", loss.item())

# W is random, so the predictions are poor and the loss is high (random guessing over 27 characters gives about 3.3).
# so we will train it and make it better:
# compute the gradient of the loss with respect to W, then nudge W to lower the loss.


# ----------------------------------------------------------------------------------------------------------------------
# 6. Backward pass
# ----------------------------------------------------------------------------------------------------------------------

# clear any old gradient so it doesn't add on top of the new one (None works like zero)
W.grad = None

# loss.backward() walks back through all the steps above (like micrograd) and fills W.grad:
# for each of the 27x27 numbers in W, how much does the loss go up if that number goes up a little?
loss.backward()
assert W.grad is not None
print("W.grad shape:", W.grad.shape)  # same shape as W


# ----------------------------------------------------------------------------------------------------------------------
# 7. Update (one step of gradient descent)
# ----------------------------------------------------------------------------------------------------------------------

# The gradient points in the direction where the loss goes UP, so we move W the opposite way (the minus sign).
# 0.1 is the learning rate: how big a step we take.
# .data changes the numbers directly, without PyTorch tracking this update as part of the graph.
W.data += -0.1 * W.grad

# W is now slightly better. To see the loss drop, run the forward pass and the loss again.
# The next step is to put sections 4 to 7 in a loop, so W improves many times.


# ----------------------------------------------------------------------------------------------------------------------
# 8. Training loop (gradient descent)
# ----------------------------------------------------------------------------------------------------------------------

# gradient descent
for k in range(100):
    # forward pass
    xenc = F.one_hot(
        xs, num_classes=num_chars
    ).float()  # input to the network: one-hot encoding
    logits = xenc @ W  # predict log-counts
    counts = logits.exp()  # counts, equivalent to N
    probs = counts / counts.sum(1, keepdim=True)  # probabilities for next character
    # TODO(user): why the 0.01 * (W**2).mean() penalty (compare with the (N + 1) smoothing in part 2)
    loss = -probs[torch.arange(num_examples), ys].log().mean() + 0.01 * (W**2).mean()
    print(loss.item())

    # backward pass
    W.grad = None  # set to zero the gradient
    loss.backward()

    # update
    assert W.grad is not None
    # TODO(user): why the step size is 50 here but 0.1 in section 7
    W.data += -50 * W.grad


# ----------------------------------------------------------------------------------------------------------------------
# 9. Sample names from the trained network
# ----------------------------------------------------------------------------------------------------------------------

for i in range(5):
    out = []
    ix = 0
    while True:
        # ------------
        # BEFORE:
        # p = P[ix]
        # ------------
        # NOW:
        xenc = F.one_hot(torch.tensor([ix]), num_classes=num_chars).float()
        logits = xenc @ W  # predict log-counts
        counts = logits.exp()  # counts, equivalent to N
        p = counts / counts.sum(1, keepdim=True)  # probabilities for next character
        # ------------

        ix = int(
            torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        )
        out.append(itos[ix])
        if ix == 0:
            break
    print("".join(out))
