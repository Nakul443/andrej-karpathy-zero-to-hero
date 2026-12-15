"""
previously we have been using loss.backward()
now we will remove that and add backprop manually on the level of tensors

this vid4 is only for learning and debugging purposes, nowadays no one calculates this stuff by hand
you simply use loss.backward()
"""
# Video: TODO(user): timestamp link
# Reading order: part1 -> part2 -> part3
# New in this part: TODO
# Deliberately NOT done (and why): TODO

import random
from pathlib import Path

import matplotlib.pyplot as plt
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
# forward pass, "chunkated" into smaller steps that are possible to backward one at a time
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
# utility function to compare manual gradients to PyTorch gradients
# --------------------------------------------------------------------------------------------------

"""
ex = torch.all(dt == t.grad).item()
Checks whether every single number in dt and t.grad is bit-for-bit identical.
    .item() converts the 0D boolean tensor into a standard Python True or False.
    Getting exact: True means your math and floating-point operation order match PyTorch's graph down to the last bit.

app = torch.allclose(dt, t.grad)
    Checks whether dt and t.grad are close within floating-point tolerances (by default rtol=1e-05, atol=1e-08 in PyTorch).
    Useful when tiny rounding differences happen even if the math is right.

maxdiff = (dt - t.grad).abs().max().item()
    Computes the elementwise difference dt - t.grad, takes the absolute value .abs(),
        finds the largest single discrepancy .max(), and extracts it as a Python float with .item().
    Tells you how far off your manual gradient is if exact or approximate is False
        (for example, 0.0 when exact, or 1e-16 / 1e-7 when very close).

print(f'{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}')
    Formats all three checks into a clean, aligned single-line report for each tensor
    so you can verify your backprop step by step as you work backward from loss.
"""


def cmp(s, dt, t):
    ex = torch.all(
        dt == t.grad
    ).item()  # Bit-for-bit identical (every single bit of the 32-bit float must match)
    app = torch.allclose(
        dt, t.grad
    )  # Numerically close within floating-point tolerance (atol=1e-8, rtol=1e-5)
    maxdiff = (dt - t.grad).abs().max().item()
    print(
        f"{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}"
    )


# --------------------------------------------------------------------------------------------------
# Exercise 1: backprop through the whole thing manually
# backpropagating through exactly all of the variables
# as they are defined in the forward pass above, one by one
# --------------------------------------------------------------------------------------------------
# when to use .sum(...), keepdim and torch.ones_like: see part1_when_to_use_sum.md

"""
SMALL HACK:

create a chain from input to output, it'll make visualizing back propagation easily

eg: norm_logits --(exp)--> counts --(sum)--> counts_sum ---(some_operation)----> counts_sum_inv ---...... so on
"""
# (the picture of this chain: part1_node_connections.jpeg in this folder)

# will hold the derivative of the loss with respect to all the elements of log probs
dlogprobs = torch.zeros_like(logprobs)  # d(loss) / d(logprobs)
dlogprobs[range(n), Yb] = -1.0 / n
# why -1/n, and why all other entries are 0: see part1_explanation_of_dlogprobs.txt

dprobs = 1.0 / probs * dlogprobs
"""
# dprobs = d(loss) / d(probs) = d(loss) / d(logprobs) x d(logprobs) / d(probs)
# logprobs = log(probs)
# d(logprobs) = d(log(probs)) = 1/probs [cuz d(log(x)) = 1/x]
"""

dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)
"""
# dcounts_sum_inv = d(loss) / d(counts_sum_inv) = d(loss) / d(logprobs) x d(logprobs) / d(probs) x d(probs) / d(counts_sum_inv)
# dprobs = d(loss) / d(logprobs) x d(logprobs) / d(probs)
# d(probs) / d(counts_sum_inv) = d(counts * counts_sum_inv) / d(counts_sum_inv) = counts

# print(counts.shape) # output: torch.Size([32, 27])
# print(counts_sum_inv.shape) # output: torch.Size([32,1])
"""

dcounts = counts_sum_inv * dprobs
"""
d(loss)/d(counts) = d(loss) / d(logprobs) x d(logprobs) / d(probs) x d(probs) / d(counts)
                  = dprobs * counts_sum_inv
"""

dcounts_sum = (-(counts_sum**-2)) * dcounts_sum_inv
"""
d(loss)/d(counts_sum) = d(loss) / d(logprobs) x d(logprobs) / d(probs) x d(probs) / d(counts_sum_inv) x d(counts_sum_inv) / d(counts_sum)
d(loss) / d(counts_sum_inv) = dcounts_sum_inv x d(counts_sum_inv) / d(counts_sum) = dcounts_sum_inv x (*use derivate knowledge*)
"""

dcounts += torch.ones_like(counts) * dcounts_sum
"""
print(counts.shape) # output: torch.Size([32, 27])
print(counts_sum.shape) # output: torch.Size([32, 1])

# according to pytorch broadcasting rules, the result will be [32, 27]
# we don't really need 'torch.ones_like(counts)'
# dcounts += dcounts_sum works as well
"""

dnorm_logits = (
    counts * dcounts
)  # cuz counts = norm_logits.exp() and derivate of exponential is the exponential
"""
d(loss) / d(norm_logits) = d(loss) / d(logprobs) x d(logprobs) / d(probs) x d(probs) / d(counts_sum_inv) x d(counts_sum_inv) / d(counts_sum) x d(counts_sum) / d(norm_logits)
                         = dcounts x d(counts_sum) / d(norm_logits)
"""

dlogits = dnorm_logits.clone()
"""
norm_logits = logits - logit_maxes
logits shape: (32, 27)
logit_maxes shape: (32, 1)
norm_logits shape: (32, 27)

norm_logits[i, j] = logits[i, j] - logit_maxes[i, 0]. The derivative of x - c with respect to x is 1

"""


dlogit_maxes = (-dnorm_logits).sum(1, keepdim=True)
"""
why??

print(norm_logits.shape) # output: torch.Size([32, 27])
print(logits.shape) # output: torch.Size([32, 27])
print(logit_maxes.shape) # output: torch.Size([32, 1])
"""

dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes
"""

Without subtracting the max, norm_logits.exp() (counts) can blow up to inf if any logit is large
(like 100.0, since e^100 overflows float32).
Subtracting the largest logit in row i makes the biggest value in that row 0.0 (and all others <= 0.0),
so exp(...) stays safely between 0.0 and 1.0 — while keeping all softmax probabilities 100% unchanged.


Forward pass:
    logit_maxes = logits.max(1, keepdim=True).values
    picks only the single largest element in each row i (at column index k = logits.max(1).indices[i]).

Shape & math logic:
    logits.max(1).indices has shape (32,)
    the winning column index for each of the 32 rows.

F.one_hot(..., num_classes=27) turns those 32 indices into a (32, 27)
mask of 1s (at the max position in each row) and 0s everywhere else.

dlogit_maxes has shape (32, 1) and broadcasts across the 27 columns,
so only the winning position in each row gets 1 * dlogit_maxes[i, 0] and all other 26 entries get 0.

"""

dh = dlogits @ W2.T
"""
print(dlogits.shape) # output: torch.Size([32, 27])
print(h.shape) # output: torch.Size([32, 64])
print(W2.shape) # output: torch.Size([64, 27])
print(b2.shape) # output: torch.Size([27])

don't remember any formulas:
    just do:
    logits.shape @ W2.T.shape
         [32,27] @ [27,64]

resulting shape cuz of matrix multiplication rules: [32,64]
"""

dW2 = h.T @ dlogits
"""
print(dlogits.shape) # output: torch.Size([32, 27])
print(h.shape) # output: torch.Size([32, 64])
print(W2.shape) # output: torch.Size([64, 27])
print(b2.shape) # output: torch.Size([27])

don't remember any formulas:
    just do:
    h.T.shape @ logits.shape
     [64, 32] @ [32, 27]
"""

db2 = dlogits.sum(0)
"""
print(dlogits.shape) # output: torch.Size([32, 27])
print(h.shape) # output: torch.Size([32, 64])
print(W2.shape) # output: torch.Size([64, 27])
print(b2.shape) # output: torch.Size([27])


"""

dhpreact = (1.0 - h**2) * dh
"""
d(loss) / d(hpreact) = d(h) / d(hpreact) * dh
"""

dbngain = (dhpreact * bnraw).sum(0, keepdim=True)
"""
print(bngain.shape) # output: torch.Size([1, 64])
# dhpreact * bnraw should match the size of dbngain

bngain[0, j] multiplies column j across all 32 rows of bnraw.

Each row gives dhpreact[i, j] * bnraw[i, j].
.sum(0, keepdim=True) adds all 32 row contributions per column and keeps shape (1, 64), matching bngain.

d(loss) / d(bngain) = dhpreact * d(hpreact) / d(bngain)

print(hpreact.shape) # output: torch.Size([32, 64])

print(bnraw.shape) # output: torch.Size([32, 64])
"""

dbnraw = bngain * dhpreact
"""
print(bnraw.shape) # output: torch.Size([32, 64])
# bngain * dhpreact should match the size of dbnraw

d(loss) / d(bnraw) = dhpreact * d(hpreact) / d(bnraw)

print(hpreact.shape) # output: torch.Size([32, 64])
print(bngain.shape) # output: torch.Size([1, 64])
"""

dbnbias = dhpreact.sum(0, keepdim=True)
"""
d(loss)/d(bnbias) = dhpreact * d(hpreact)/d(bnbias)

print(bnbias.shape) # output: torch.Size([1, 64])


print(hpreact.shape) # output: torch.Size([32, 64])
print(bngain.shape) # output: torch.Size([1, 64])
print(bnraw.shape) # output: torch.Size([32, 64])
"""

dbndiff = dbnraw * bnvar_inv
"""
d(loss)/d(bndiff) = dbnraw * d(bnraw)/d(bndiff)

print(bngain.shape) # output: torch.Size([1, 64])
print(bnraw.shape) # output: torch.Size([32, 64])
print(bnvar_inv.shape) # output: torch.Size([1,64])
"""

dbnvar_inv = (dbnraw * bndiff).sum(0, keepdim=True)
"""
d(loss)/d(bnvar_inv) = dbnraw * d(bnraw)/d(bnvar_inv)

print(bngain.shape) # output: torch.Size([1, 64])
print(bnraw.shape) # output: torch.Size([32, 64])
print(bnvar_inv.shape) # output: torch.Size([1,64])
"""

dbnvar = dbnvar_inv * (-0.5 * (bnvar + 1e-5) ** -1.5)

dbndiff2 = dbnvar * (1.0 / (n - 1)) * torch.ones_like(bndiff2)
"""
d(loss) / d(bndiff2) = d(loss) / d(bnvar) * d(bnvar) / d(bndiff2)
                      = dbnvar * (1 / (n - 1))

dbndiff2 = dbnvar * (1.0 / (n - 1)) does the exact same thing as torch.ones_like

                      
Forward pass: bnvar = 1/(n-1) * (bndiff2).sum(0, keepdim=True)
bndiff2 has shape (32, 64)
bnvar has shape (1, 64). 

Math & shape logic:
    Each of the 32 rows in column j is multiplied by 1 / (n - 1) and summed into bnvar[0, j].
    So each element of bndiff2 receives dbnvar * (1.0 / (n - 1)).

Note: torch.ones_like(bndiff2) is just an explicit visual helper—dbnvar * (1.0 / (n - 1))
    broadcasts (1, 64) to (32, 64) automatically.

print(bnvar.shape) # output: torch.Size([1,64])
print(bndiff2.shape) # output: torch.Size([32,64])
"""

dbndiff += dbndiff2 * (2 * bndiff)

dhprebn = dbndiff.clone()
"""
Forward pass: bndiff = hprebn - bnmeani


d(loss)/d(hprebn) = dbndiff * d(bndiff)/d(hprebn) = 1 * dbndiff

print(bndiff.shape) # output: torch.Size([32, 64])
print(hprebn.shape) # output: torch.Size([32, 64])
print(bnmeani.shape) # output: torch.Size([1, 64])
"""

dbnmeani = (dbndiff * -torch.ones_like(bndiff)).sum(0)
"""
Forward pass: bndiff = hprebn - bnmeani

d(loss) / d(bnmeani) = d(loss) / d(bndiff) * d(bndiff) / d(bnmeani)
                       = dbndiff * (-1) summed over the 32 rows (axis 0)

print(bndiff.shape) # output: torch.Size([32, 64])
print(hprebn.shape) # output: torch.Size([32, 64])
print(bnmeani.shape) # output: torch.Size([1, 64])
"""


dhprebn += 1.0 / n * torch.ones_like(hprebn) * dbnmeani
"""
Forward pass: bnmeani = 1/n * hprebn.sum(0, keepdim=True)

d(loss)/d(hprebn) = dbnmeani * d(bnmeani) / d(hprebn)
"""

dembcat = dhprebn @ W1.T
"""
matrix multiplication

print(hprebn.shape) # output: torch.Size([32, 64])
print(embcat.shape) # output: torch.Size([32, 30])
print(W1.shape) # output: torch.Size([30, 64])
print(b1.shape) # output: torch.Size([64])

don't remember any formulas:
    just do:
        dhprebn @ W1.T
       [32, 64] @ [64, 30]
"""

dW1 = embcat.T @ dhprebn
"""
matrix multiplication

print(hprebn.shape) # output: torch.Size([32, 64])
print(embcat.shape) # output: torch.Size([32, 30])
print(W1.shape) # output: torch.Size([30, 64])
print(b1.shape) # output: torch.Size([64])

don't remember any formulas:
    just do:
        embcat.T @ dhprebn
        [30, 32] @ [32, 64]

"""

db1 = dhprebn.sum(0)
"""
Forward pass: hprebn = embcat @ W1 + b1

d(loss) / d(b1[j]) = sum_over_i( d(loss) / d(hprebn[i, j]) * d(hprebn[i, j]) / d(b1[j]) )
                   = sum_over_i( dhprebn[i, j] * 1 )
                   = dhprebn.sum(0)

dhprebn shape: (32, 64)
b1 shape: (64,)

"""

demb = dembcat.view(emb.shape)
"""
Forward pass: embcat = emb.view(emb.shape[0], -1)

emb shape: (32, 3, 10) (32 examples, 3 characters, 10 embedding dims)
embcat shape: (32, 30) (3 x 10 flattened into 30)

Math & shape logic:
    .view(...) just reshapes the numbers without changing their values or math.
    In backprop, dembcat ((32, 30)) has the exact same elements in the same order — we just
    .view(emb.shape) back into (32, 3, 10) to match emb.

print(embcat.shape) # output: torch.Size([32, 30])
print(demb.shape) # output: torch.Size([32, 3, 10])
print(emb.shape) # output: torch.Size([32, 3, 10])
"""


dC = torch.zeros_like(C)  # start with shape [27, 10] of all 0.0s
# k loops over the 32 rows of Xb
for k in range(Xb.shape[0]):  # k = 0, 1, ..., 31 (which example in the batch?)
    # j loops over the 3 columns of Xb (the 3 context characters).
    for j in range(Xb.shape[1]):
        ix = Xb[k, j]  # checks which character (0 to 26) was sitting at (k, j)
        dC[ix] += demb[
            k, j
        ]  # takes the 10-number gradient vector demb[k, j] (shape [10,]) and adds it into row ix of dC (shape [10,])

"""
Forward pass: emb = C[Xb]

C shape: (27, 10) (27 characters in vocabulary, 10-dim embedding each)
Xb shape: (32, 3) (32 examples, each with 3 character indices)
emb shape: (32, 3, 10)

Math & shape logic: C[Xb] indexes into C to copy rows into emb.
A single character index ix = Xb[k, j] can appear multiple times across the 32 x 3 batch
    (for example, 0 for '.' shows up repeatedly at the start of names).
Every time ix is selected at (k, j), emb[k, j] gets a piece of gradient demb[k, j].
So dC starts as all zeros ((27, 10)), loops over every example k and position j,
    looks up ix = Xb[k, j], and adds (+=) demb[k, j] into dC[ix] so repeated characters
    accumulate all their gradients instead of overwriting each other.

print(emb.shape) # output : torch.Size([32, 3, 10]) # 32 examples, each with 3 characters and 10 dimensional embeddings
print(C.shape) # output: torch.Size([27,10])
print(Xb.shape) # output: torch.Size([32, 3])

print(Xb[:5])
# output:
tensor([[1, 1, 4],
        [18, 14, 1],
        [11, 5, 9],
        [0, 0, 1],
        [12, 15, 14]])
"""


cmp("logprobs", dlogprobs, logprobs)
cmp("probs", dprobs, probs)
cmp("counts_sum_inv", dcounts_sum_inv, counts_sum_inv)
cmp("counts_sum", dcounts_sum, counts_sum)
cmp("counts", dcounts, counts)
cmp("norm_logits", dnorm_logits, norm_logits)
cmp("logit_maxes", dlogit_maxes, logit_maxes)
cmp("logits", dlogits, logits)
cmp("h", dh, h)
cmp("W2", dW2, W2)
cmp("b2", db2, b2)
cmp("hpreact", dhpreact, hpreact)
cmp("bngain", dbngain, bngain)
cmp("bnbias", dbnbias, bnbias)
cmp("bnraw", dbnraw, bnraw)
cmp("bnvar_inv", dbnvar_inv, bnvar_inv)
cmp("bnvar", dbnvar, bnvar)
cmp("bndiff2", dbndiff2, bndiff2)
cmp("bndiff", dbndiff, bndiff)
cmp("bnmeani", dbnmeani, bnmeani)
cmp("hprebn", dhprebn, hprebn)
cmp("embcat", dembcat, embcat)
cmp("W1", dW1, W1)
cmp("b1", db1, b1)
cmp("emb", demb, emb)
cmp("C", dC, C)
