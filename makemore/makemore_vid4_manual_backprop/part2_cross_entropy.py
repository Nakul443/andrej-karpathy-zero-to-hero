"""
in the previous part, we implemented back prop piece by piece
but when you actually sit and write it all down at once
you will notice that many of those expressions will cancel each other out
and the overall calculation can be significantly shorter and easier to implement
than doing that entire tiring process that we have done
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

chars = sorted(list(set("".join(words))))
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
            ix = stoi[ch]  # the character we want to predict
            X.append(context)
            Y.append(ix)
            context = context[1:] + [
                ix
            ]  # slide the window: drop the oldest, add the new one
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

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
C = torch.randn((vocab_size, n_embd), generator=g)
# Layer 1
W1 = (
    torch.randn((n_embd * block_size, n_hidden), generator=g)
    * (5 / 3)
    / ((n_embd * block_size) ** 0.5)
)
b1 = (
    torch.randn(n_hidden, generator=g) * 0.1
)  # using b1 just for fun, it's useless because of the BatchNorm layer (it subtracts the mean anyway)
# Layer 2
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.1
b2 = torch.randn(vocab_size, generator=g) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden)) * 0.1 + 1.0
bnbias = torch.randn((1, n_hidden)) * 0.1

# Note: I am initializing many of these parameters in non-standard ways
# because sometimes initializing with e.g. all zeros could mask an incorrect
# implementation of the backward pass.

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
# print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
    p.requires_grad = True

# --------------------------------------------------------------------------------------------------
# creating a minibatch
# --------------------------------------------------------------------------------------------------


batch_size = 32
n = batch_size  # a shorter variable also, for convenience
# construct a minibatch
# print(Xtr.shape) # output: torch.Size([182625, 3])
# print(Xtr.shape[0]) # output: 182625
# print(Xtr[0].shape) # output: torch.Size([3])
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y
# Yb is an array with all the correct answers for that particular index


# --------------------------------------------------------------------------------------------------
# 4. Forward pass
# --------------------------------------------------------------------------------------------------

emb = C[Xb]  # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors

# Linear layer 1
hprebn = embcat @ W1 + b1  # hidden layer pre-activation

# BatchNorm layer
"""
NOTE: look at batchnorm_layer.png image to understand the variables below
"""
# (the image uses the paper's names and 1/m; the code below uses 1/(n-1), Bessel's correction)
bnmeani = 1 / n * hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani  # centers each row around batch mean
bndiff2 = bndiff**2  # squares each difference
bnvar = (
    1 / (n - 1) * (bndiff2).sum(0, keepdim=True)
)  # note: Bessel's correction (dividing by n-1, not n)
bnvar_inv = (bnvar + 1e-5) ** -0.5  # inverse standard deviation
bnraw = bndiff * bnvar_inv  # normalized activations
hpreact = bngain * bnraw + bnbias  # scales by bngain and shifts by bnbias

# Non-Linearity
h = torch.tanh(hpreact)  # hidden layer

# Linear layer 2
logits = h @ W2 + b2  # output layer

# cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values  # taking the max from each row
norm_logits = logits - logit_maxes  # subtract max for numerical stability
counts = norm_logits.exp()  # to make the logits positive
counts_sum = counts.sum(1, keepdim=True)
counts_sum_inv = (
    counts_sum**-1
)  # if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact...
probs = counts * counts_sum_inv
logprobs = probs.log()
print(logprobs.shape)  # output: torch.Size([32, 27])
loss = -logprobs[range(n), Yb].mean()
# only 32 numbers will participate in the loss calculation

# PyTorch backward pass
for p in parameters:
    p.grad = None
for t in [
    logprobs,
    probs,
    counts,
    counts_sum,
    counts_sum_inv,  # afaik there is no cleaner way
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
# Why F.cross_entropy is preferred
# --------------------------------------------------------------------------------------------------

loss_fast = F.cross_entropy(logits, Yb)
print(loss_fast.item(), "diff:", (loss_fast - loss).item())
"""
F.cross_entropy combines softmax + NLL loss in a single fused kernel:
- Forward pass: faster and numerically stable (avoids allocating intermediate tensors).
- Backward pass: uses the simplified analytic gradient directly: dlogits = (probs - one_hot) / n.
"""


# --------------------------------------------------------------------------------------------------
# 5. Manual dlogits calculation and verification
# --------------------------------------------------------------------------------------------------
# (Exercise 2 of the lecture. The handwritten derivation is part2_cross_entropy_derivation.png in this folder)

"""
Result of backpropagating cross entropy in one step (dloss / dlogits):
    dloss / dl_i = p_i - 1   if i == y (correct class)
    dloss / dl_i = p_i       if i != y (incorrect class)

In vector form across the batch of size n (averaged loss):
    dlogits = (probs - one_hot(y)) / n

Intuition:
- Wrong classes get pushed down proportional to predicted probability (+p_i).
- Correct class gets pushed up by (p_y - 1).
"""


def cmp(s, dt, t):
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(
        f"{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}"
    )


# Calculate dlogits directly in 3 lines:
dlogits = F.softmax(logits, 1)  # p_i for all classes
dlogits[range(n), Yb] -= 1  # p_i - 1 for the correct classes (i == y)
dlogits /= n  # divide by batch size n because loss is averaged (.mean())

# Compare manual gradient against PyTorch autograd
cmp("logits", dlogits, logits)

# --------------------------------------------------------------------------------------------------
# 6. Visualization & Intuition: "The Tug of War / Pulley System"
# --------------------------------------------------------------------------------------------------

"""
Karpathy's "Force / Pulley" Intuition:
- Look at dlogits: dlogits[i] = (probs[i] - 1_y) / n.
- Remember: in gradient descent, we update: logits -= lr * dlogits.
  * For incorrect characters: gradient is positive (+p_i), so -lr * dlogits pulls that logit DOWN.
    The amount it gets pulled down is directly proportional to how much probability (p_i)
    the model mistakenly gave it!
  * For the correct character: gradient is negative (p_y - 1 <= 0), so -lr * dlogits pushes that logit UP.
  * Notice the sum of rows: sum_i(dlogits) = sum_i(p_i) - 1 = 1 - 1 = 0!
    The forces are in exact equilibrium across each row. Every push down on wrong logits
    is balanced by an equal and opposite pull up on the correct logit.
- The entire neural network acts like a massive "pulley / spring system":
  * This gradient at the output pulls up on the correct branch and pulls down on the wrong ones.
  * Backpropagation routes this physical "tug" all the way back through W2, BatchNorm, W1, and C,
    adjusting every single weight so next time the correct logit is higher and wrong ones are lower.

When plotted with plt.imshow(dlogits.detach(), cmap='gray'):
- Shape is (32, 27): 32 examples in rows, 27 character classes in columns.
- The background is mostly light gray / positive numbers (+p_i / n) — gentle downward pulls on wrong classes.
- Exactly one black cell per row (the negative value (p_y - 1) / n) — a strong upward tug on the correct class.
"""

# plt.figure(figsize=(8, 8))
# plt.imshow(dlogits.detach(), cmap='gray')
