"""
Exercise 3: Backprop through BatchNorm all in one go

In part 1, we backpropagated through BatchNorm step by step across 8 intermediate steps:
    dbnraw -> dbndiff -> dbnvar_inv -> dbnvar -> dbndiff2 -> dbndiff -> dbnmeani -> dhprebn

In this file, we derive and implement the analytic gradient of the entire BatchNorm layer
in a single line of code, bypassing all intermediate allocations!
"""
# Video: TODO(user): timestamp link
# Reading order: part1 -> part2 -> part3
# New in this part: TODO
# Deliberately NOT done (and why): TODO

import random
from pathlib import Path

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------
# 1. Load dataset & build vocabulary
# --------------------------------------------------------------------------------------------------

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}  # {a: 1, b: 2, ...}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # {1: a, 2: b, ...}
vocab_size = len(itos)  # 27 characters

# --------------------------------------------------------------------------------------------------
# 2. Build dataset splits (80% train, 10% dev, 10% test)
# --------------------------------------------------------------------------------------------------

block_size = 3  # context length: how many characters to take to predict the next one


def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size  # start of a name: three '.' characters
        for ch in w + ".":
            ix = stoi[ch]  # character we want to predict
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]  # slide window
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


random.seed(42)
shuffled_words = words.copy()
random.shuffle(shuffled_words)

n1 = int(0.8 * len(shuffled_words))  # cutoff for 80%
n2 = int(0.9 * len(shuffled_words))  # cutoff for 90%

Xtr, Ytr = build_dataset(shuffled_words[:n1])
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])
Xte, Yte = build_dataset(shuffled_words[n2:])

# generator for parameter initialization
g = torch.Generator().manual_seed(2147483647)  # for reproducibility

# --------------------------------------------------------------------------------------------------
# 3. Defining the parameters
# --------------------------------------------------------------------------------------------------

n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 64  # the number of neurons in the hidden layer of the MLP

C = torch.randn((vocab_size, n_embd), generator=g)
# Layer 1
W1 = (
    torch.randn((n_embd * block_size, n_hidden), generator=g)
    * (5 / 3)
    / ((n_embd * block_size) ** 0.5)
)
b1 = torch.randn(n_hidden, generator=g) * 0.1
# Layer 2
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.1
b2 = torch.randn(vocab_size, generator=g) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden)) * 0.1 + 1.0
bnbias = torch.randn((1, n_hidden)) * 0.1

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
for p in parameters:
    p.requires_grad = True

# --------------------------------------------------------------------------------------------------
# 4. Constructing a minibatch
# --------------------------------------------------------------------------------------------------

batch_size = 32
n = batch_size  # shorter variable for convenience
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]

# --------------------------------------------------------------------------------------------------
# 5. Forward pass (chunkated step-by-step for validation)
# --------------------------------------------------------------------------------------------------

emb = C[Xb]  # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors

# Linear layer 1
hprebn = embcat @ W1 + b1  # hidden layer pre-activation

# BatchNorm layer (chunkated)
bnmeani = 1 / n * hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani  # centers each row around batch mean
bndiff2 = bndiff**2  # squares each difference
bnvar = (
    1 / (n - 1) * (bndiff2).sum(0, keepdim=True)
)  # Bessel's correction (dividing by n-1)
bnvar_inv = (bnvar + 1e-5) ** -0.5  # inverse standard deviation
bnraw = bndiff * bnvar_inv  # normalized activations
hpreact = bngain * bnraw + bnbias  # scale and shift

# Non-Linearity
h = torch.tanh(hpreact)

# Linear layer 2
logits = h @ W2 + b2

# Cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdim=True)
counts_sum_inv = counts_sum**-1
probs = counts * counts_sum_inv
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()

# PyTorch backward pass (ground truth)
for p in parameters:
    p.grad = None
for t in [
    logprobs,
    probs,
    counts,
    counts_sum,
    counts_sum_inv,
    norm_logits,
    logit_maxes,
    logits,
    h,
    hpreact,
    bnraw,
    bnvar_inv,
    bnvar,
    bndiff2,
    bndiff,
    hprebn,
    bnmeani,
    embcat,
    emb,
]:
    t.retain_grad()
loss.backward()

# --------------------------------------------------------------------------------------------------
# Utility function to compare manual gradients to PyTorch autograd gradients
# --------------------------------------------------------------------------------------------------


def cmp(s, dt, t):
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(f"{s:15s} | exact: {ex!s:5s} | approximate: {app!s:5s} | maxdiff: {maxdiff}")


# --------------------------------------------------------------------------------------------------
# Forward pass: All in one go
# --------------------------------------------------------------------------------------------------

# In practice, BatchNorm forward is simply:
hpreact_fast = (
    bngain
    * (hprebn - hprebn.mean(0, keepdim=True))
    / torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5)
    + bnbias
)
print("Forward max diff:", (hpreact_fast - hpreact).abs().max().item())

# --------------------------------------------------------------------------------------------------
# Backward pass: Up to dhpreact (using our fast cross-entropy gradient from Part 2)
# --------------------------------------------------------------------------------------------------

# 1. Output gradient from Cross-Entropy (from Part 2)
dlogits = F.softmax(logits, 1)
dlogits[range(n), Yb] -= 1
dlogits /= n

# 2. Backprop through Linear Layer 2 and Tanh
dh = dlogits @ W2.T
dhpreact = (1.0 - h**2) * dh
cmp("hpreact", dhpreact, hpreact)

# --------------------------------------------------------------------------------------------------
# Exercise 3: Backprop through BatchNorm all in one go
# --------------------------------------------------------------------------------------------------

"""
Instead of backpropagating through BatchNorm step by step across 8 intermediate steps
(dbnraw -> dbndiff -> dbnvar_inv -> dbnvar -> dbndiff2 -> dbndiff -> dbnmeani -> dhprebn),
we differentiate the full batchnorm formula with respect to its input all at once.

When we simplify the resulting expression algebraically, all intermediate variables collapse
into a single vectorized formula below.
(See part3_handwritten_derivation_batchnorm_layer.png for the step-by-step calculus proofs.)

Note:
- The factor n / (n - 1) on the third term accounts for Bessel's correction dividing by (n - 1) in bnvar.
"""

# --------------------------------------------------------------------------------------------------

"""
NOTE: look at part3_final_formula.png
"""

# The simplified one-go solution:
dhprebn = (
    bngain
    * bnvar_inv
    / n
    * (
        n * dhpreact
        - dhpreact.sum(0, keepdim=True)
        - (n / (n - 1)) * bnraw * (dhpreact * bnraw).sum(0, keepdim=True)
    )
)

cmp("hprebn", dhprebn, hprebn)

# --------------------------------------------------------------------------------------------------
# Intuition behind the three terms of dhprebn:
# --------------------------------------------------------------------------------------------------

"""
Look at the bracketed expression:
    n * dhpreact - sum(dhpreact) - (n / (n-1)) * bnraw * sum(dhpreact * bnraw)

1. First term: `n * dhpreact`
   The raw gradient coming straight through from the output.
   If BatchNorm did no normalization, each sample would just receive its own gradient.

2. Second term: `- sum(dhpreact)`
   BatchNorm subtracts the mean in the forward pass.
   Subtracting the average gradient ensures that the sum of gradients across the batch is 0:
   sum(dhprebn) = 0. BatchNorm prevents the entire batch from shifting its mean together.

3. Third term: `- bnraw * sum(dhpreact * bnraw)`
   BatchNorm divides by the standard deviation in the forward pass.
   This projects out any gradient direction that would merely scale the batch's variance.
   If dhpreact aligns with bnraw (trying to expand the variance), this term subtracts that component out!

Summary:
BatchNorm strips away both the mean shift and the variance scaling from the gradient,
leaving only the relative shape of the activations to be updated!
"""
