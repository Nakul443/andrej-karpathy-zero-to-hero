"""
previously we built an MLP with only 1 hidden layer
which took in 3 inputs and gave out 1 output (the 4th predicted character)


now we'll build a deeper, more complex network:
- take more characters in a sequence as an input
- not feed all the characters into a single hidden layer
        because that squashes too much information too quickly
- we will build a model that progressively fuses this information
        to make its guess about the next character in a sequence

taking the stuff from makemore_vid3 and pytorchifying it
"""

"""
NOTE: open the makemore_vid3 folder next to it for reference

"""


# -----------------------------------------------------------------------------------------------------------

import random
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt  # for making figures
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------
# Execution Controls
# --------------------------------------------------------------------------------------------------
TRAIN = True  # set to True when you want to run the training loop
EVAL = True  # evaluate loss on train and validation sets
SAMPLE = False  # sample generated names from the model
PLOT = True  # plot loss curve and save to this directory

plots_dir = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------------------------------------
# 1. Load Dataset & Build Character Vocabulary (stoi / itos)
# --------------------------------------------------------------------------------------------------------------------

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}  # {a: 1, b: 2, ...}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # {1: a, 2: b, ...}
vocab_size = len(itos)  # 27 characters

# --------------------------------------------------------------------------------------------------------------------
# 2. Sliding Window Dataset Construction (Context: 8 Characters)
# --------------------------------------------------------------------------------------------------------------------

block_size = 8  # context length: how many characters to take to predict the next one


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

# 182625 in this case
# xtr: torch.Size([total no. of examples created from 80% of names, block_size])
# ytr: torch.Size([each entry is a single integer representing the true next character that follows 3-character context in xtr[i]])
Xtr, Ytr = build_dataset(shuffled_words[:n1])
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])
Xte, Yte = build_dataset(shuffled_words[n2:])

# generator for parameter initialization
g = torch.Generator().manual_seed(2147483647)  # for reproducibility

# --------------------------------------------------------------------------------------------------------------------
# 3. Modular PyTorch-like Layer Classes (Linear, BatchNorm1d, Tanh, Embedding, FlattenConsecutive, Sequential)
# --------------------------------------------------------------------------------------------------------------------


class Linear:
    # fan_in - number of input features per row
    # fan_out - number of output features (neurons)
    def __init__(self, fan_in, fan_out, bias=True):

        # fan_in**0.5 is kaiming init so that output variance stays near 1 when inputs have variance 1
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5

        # usually this bias doesn't matter when we use a BatchNorm layer cuz the layer subtracts the mean anyway
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight  # matrix multiplication
        if self.bias is not None:
            self.out += self.bias
        return self.out

    # list of learnable tensors in this layer
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


# ------------------------------------------------------------------------------

# slight bug in the batchnorm1d layer
# Why `dim_reduce = 0 if x.ndim == 2 else (0, 1)` in BatchNorm1d?
"""
Why `dim_reduce = 0 if x.ndim == 2 else (0, 1)` in BatchNorm1d?

1. What `.ndim` does:
   - `.ndim` returns the number of dimensions (axes) of a tensor as an integer
     (e.g., 2 for [B, C], 3 for [B, T, C]).

2. Why `0` for 2D and `(0, 1)` for 3D:
   - In BatchNorm1d, the last axis is the feature/channel dimension C (size `dim`, e.g., 68).
   - Each feature channel needs its own mean and variance so it is normalized using its
     own distribution rather than being mixed with other feature channels.
   - For 2D `[B, C]`, averaging over axis `0` computes one mean/variance per channel `C`
     across all B examples in the batch.
   - For 3D `[B, T, C]`, averaging over `(0, 1)` computes one mean/variance per channel `C`
     across both B examples and T groups/time steps.

3. Why not average over the last axis (e.g., axis 2 in 3D)?
   - A 3D tensor only has axes 0, 1, and 2 (there is no axis 3).
   - Averaging over axis 2 would blend all feature channels together into a single
     number per slot, losing per-feature identity and normalizing different features with
     shared statistics. (For a 4D tensor [B, H, W, C], you would reduce over `(0, 1, 2)`—all
     axes except the last channel axis.)

4. Why `keepdim=True`?
   - Keeps size-`1` axes (`[1, C]` or `[1, 1, C]`) so broadcasting works cleanly when
     computing `(x - xmean) / torch.sqrt(xvar + self.eps)`.
"""


# Why averaging over the last dimension (feature/channel axis) in BatchNorm1d causes problems:
"""

1. Different features have different distributions:
   - Each channel (0..dim-1) acts as a separate learned feature/detector with its own
     mean and spread.
   - Averaging across the last axis blends all feature channels together into one number,
     so feature k is normalized using a mix of all features instead of its own stats.

2. Squashes relative feature differences within each slot:
   - Averaging over the last axis (with keepdim=True) yields [B, 1] or [B, T, 1] instead of
     keeping each channel separate.
   - Every feature in that slot gets the same mean subtracted and is divided by the same
     variance, distorting distinct feature signals before gamma/beta scaling.

3. Breaks running_mean / running_var alignment:
   - BatchNorm1d(dim) maintains running_mean and running_var of shape [dim] (one entry
     per feature channel) for evaluation.
   - Reducing over the last axis does not match per-channel [dim] statistics, causing shape
     or semantic mismatches during inference.

Keep dim_reduce = 0 for 2D [B, C] and (0, 1) for 3D [B, T, C] so statistics are
computed across batch/sequence positions while preserving each feature channel C.
"""


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True

        # Learnable parameters (trained via backpropagation)
        self.gamma = torch.ones(dim)  # scale multiplier (starts at 1)
        self.beta = torch.zeros(dim)  # shift offset (starts at 0)

        # Buffers: running statistics updated with momentum, NOT trained with gradients
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # Calculate forward pass
        # If x is 2D (B, C), reduce over dim 0. If x is 3D (B, T, C), reduce over dims (0, 1)
        dim_reduce = 0 if x.ndim == 2 else (0, 1)
        if self.training:
            xmean = x.mean(dim_reduce, keepdim=True)  # batch mean
            xvar = x.var(dim_reduce, keepdim=True, unbiased=True)  # batch variance
        else:
            xmean = self.running_mean
            xvar = self.running_var

        # Normalize to zero mean and unit variance, then scale & shift
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta

        # Update running buffers during training
        if self.training:
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * xmean.squeeze()
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * xvar.squeeze()
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


# ----------------------------------------------------------------

# self.weight[IX]
"""
When you do self.weight[IX]:
You look at one row of [32, 3], say row 0, which has 3 character IDs: [4, 1, 14].
You replace each ID with its 10 numbers from self.weight:
ID 4 -> 10 numbers
ID 1 -> 10 numbers
ID 14 -> 10 numbers

Now that one example has 3 characters x 10 numbers each = a block of shape [3, 10].
Do that for all 32 rows in the batch, and you get 32 blocks of [3, 10] = shape [32, 3, 10].
"""


class Embedding:
    def __init__(self, num_embeddings, embedding_dim):
        # self.weight = torch.randn((num_embeddings, embedding_dim))
        self.weight = torch.randn((num_embeddings, embedding_dim), generator=g)

    # runs when you CALL the object like a function on data (layer(x) inside Sequential.__call__)
    def __call__(self, IX):
        self.out = self.weight[IX]
        return self.out

    def parameters(self):
        return [self.weight]


# ----------------------------------------------------------------

# what does flatten consecutive(n) do
"""
Instead, FlattenConsecutive(n) groups every n consecutive characters together
starting with pairs (n = 2, which you call bigrams in your notes)
so the network can fuse nearby characters first and fuse those representations further up the tree.
"""

# what is B,T,C and why T/2
"""
B - examples
T - context window of characters
C - no of embeddings


T characters split into pairs of two
Answer - T/2
"""

# why C*n
"""
Because you are gluing n characters' vectors side-by-side into one single list of numbers for that group,
without throwing any numbers away.

Suppose n = 2 (pairing 2 characters) and C = 10 (each character has 10 numbers):
    Character A has 10 numbers
    Character B has 10 numbers

Putting Character A and Character B together into one group means that group now holds 10 + 10 = 20 numbers (C * n = 10 * 2 = 20).
If you changed n = 4 (grouping 4 characters at a time),
each group would hold 4 characters x 10 numbers = 40 numbers (C * n = 10 * 4 = 40).

Total numbers in the tensor stays the exact same:
    Before: 4 examples x 8 slots x 10 numbers = 320 numbers
    After (n=2): 4 examples x 4 groups x 20 numbers = 320 numbers
"""


# Why remove a dimension of size `1` with `x.squeeze(1)` when `x.shape[1] == 1`?
"""
Once all sequence groups fuse into a single group (`[B, 1, C]`), squeezing out axis `1` returns a clean 2D `[B, C]` tensor.
This matches standard 2D batch-feature conventions, avoids rank/shape bugs in downstream layers, and keeps shape logs readable.

Suppose you want to predict the **3rd letter** of a word from **2 letters**: `'a'` and `'b'`.

* `'a'` has 3 numbers: `[1, 0, 0]`
* `'b'` has 3 numbers: `[0, 1, 0]`

Right now, you have **two separate lists** of 3 numbers (`[1, 0, 0]` and `[0, 1, 0]`).

### What a `Linear` Neuron Does
A single neuron in a `Linear` layer takes **one combined list of inputs**,
multiplies each number by a weight, and **adds them all up** into one score:
    `score = (w1 * x1) + (w2 * x2) + ...`

### Why You MUST Flatten/Group Before `Linear`

* **If you do NOT flatten** (keep `[1, 0, 0]` and `[0, 1, 0]` separate):
    A `Linear(3, 1)` layer looks at **one 3-number list at a time**.
    It calculates a score for `'a'` alone, and a separate score for `'b'` alone.
    Those two characters **never meet** in the same dot product.

* **If you DO flatten/group** (glue them into `[1, 0, 0, 0, 1, 0]`, 6 numbers):
    Now a `Linear(6, 1)` neuron sees **both `'a'` and `'b'` in the same list** and can compute:
        `score = (w1*1 + w2*0 + w3*0) + (w4*0 + w5*1 + w6*0)`
    Now one neuron can react to the **pair** `'a'` + `'b'` together.

### Now Connect That to `Flatten` vs. `FlattenConsecutive(2)`

* **Old `Flatten` (`[B, 3, 10]` -> `[B, 30]`):** Glues **all 3 characters** into one row of 30 numbers so the layer sees all 3 at once.

* **`FlattenConsecutive(2)` (`[B, 8, 10]` -> `[B, 4, 20]`):
** Instead of gluing **all 8** characters into one giant 80-number row at once,
it glues **2 neighbors at a time** (`[0,1]`, `[2,3]`, `[4,5]`, `[6,7]`)
into 20-number groups so the first layer fuses **pairs** first, and later layers fuse bigger chunks.
"""


# FlattenConsecutive flow
"""
Three-Stage Progressive Fusion in model

Instead of a single FlattenConsecutive(block_size) followed by one hidden block,
model now stacks three FlattenConsecutive(2) stages that progressively fuse 8 -> 4 -> 2 -> 1 groups:

Level 1 (8 -> 4 pairs):
    FlattenConsecutive(2) ([B, 8, 10] -> [B, 4, 20]) -> Linear(20, 68, bias=False) -> BatchNorm1d(68) -> Tanh()
Level 2 (4 -> 2 pairs):
    FlattenConsecutive(2) ([B, 4, 68] -> [B, 2, 136]) -> Linear(136, 68, bias=False) -> BatchNorm1d(68) -> Tanh()
Level 3 (2 -> 1 fused block, squeezed to 2D):
    FlattenConsecutive(2) ([B, 2, 68] -> [B, 1, 136] -> [B, 136]) -> Linear(136, 68, bias=False) -> BatchNorm1d(68) -> Tanh()
Output layer:
    Linear(68, 27) ([B, 68] -> [B, 27] logits)
"""


class FlattenConsecutive:
    def __init__(self, n):
        self.n = n

    def __call__(self, x):
        B, T, C = x.shape
        x = x.view(B, T // self.n, C * self.n)
        if x.shape[1] == 1:
            # removes that one left alone group and "squishes the vector"
            x = x.squeeze(1)
        self.out = x
        return self.out

    def parameters(self):
        return []


# ------------------------------------------------------------------


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)  # output of 1st layer is input of 2nd layer and so on
        self.out = x  # final output
        return self.out

    def parameters(self):
        # get parameters of all layers and strectch them out into one list
        return [p for layer in self.layers for p in layer.parameters()]


# --------------------------------------------------------------------------------------------------------------------
# 4. Deep Hierarchical Network Definition (Progressive Fusion: 8 → 4 → 2 → 1)
# --------------------------------------------------------------------------------------------------------------------

n_embd = 24  # the dimensionality of the character embedding vectors
n_hidden = 68  # the number of neurons in the hidden layer of the MLP

"""
model = Sequential([...])
only creates and initializes the layers and the Sequential container;
no data (Xb) has flowed through them yet.
"""

model = Sequential(
    [
        Embedding(vocab_size, n_embd),  # [B, 8, 10]
        # Level 1: fuse 8 characters into 4 pairs (dim: 2 * 10 = 20 -> n_hidden)
        FlattenConsecutive(2),  # [B, 4, 20]
        Linear(n_embd * 2, n_hidden, bias=False),
        BatchNorm1d(n_hidden),
        Tanh(),  # [B, 4, n_hidden]
        # Level 2: fuse 4 groups into 2 groups (dim: 2 * n_hidden -> n_hidden)
        FlattenConsecutive(2),  # [B, 2, 2 * n_hidden]
        Linear(n_hidden * 2, n_hidden, bias=False),
        BatchNorm1d(n_hidden),
        Tanh(),  # [B, 2, n_hidden]
        # Level 3: fuse 2 groups into 1 group (dim: 2 * n_hidden -> n_hidden)
        FlattenConsecutive(2),  # [B, 2 * n_hidden] (squeezed to 2D)
        Linear(n_hidden * 2, n_hidden, bias=False),
        BatchNorm1d(n_hidden),
        Tanh(),  # [B, n_hidden]
        # Output classifier
        Linear(n_hidden, vocab_size),  # [B, vocab_size] (logits)
    ]
)

# Create a custom Linear function that defaults to bias=False to match the architecture
# (bias is redundant right before a BatchNorm layer because BatchNorm subtracts the batch mean)
LinearNoBias = partial(Linear, bias=False)

# parameter init
with torch.no_grad():
    last_layer = model.layers[-1]
    assert isinstance(last_layer, Linear)
    last_layer.weight *= (
        0.1  # last layer: make output distribution initially flat / less confident
    )

    # Note: With BatchNorm intervening between hidden layers, manual gain scaling (* 5/3)
    # is not strictly necessary as BatchNorm normalizes activation variances automatically.

# parameters = [C] + [p for layer in layers for p in layer.parameters()]
parameters = model.parameters()
# print(f"Number of parameters in total: {sum(p.nelement() for p in parameters)}")
for p in parameters:
    p.requires_grad = True


# --------------------------------------------------------------------------------------------------------------------
# 5. Training Loop: Mini-Batches, Forward Pass, SGD Optimization
# --------------------------------------------------------------------------------------------------------------------

# same optimization as last time
max_steps = 200000
batch_size = 32
lossi = []

if TRAIN:
    for i in range(max_steps):
        # minibatch construct
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y

        # flow of forward pass: what happens when you call logits = model(Xb)
        """
Calling logits = model(Xb) triggers Sequential.__call__,
passing your batch of character indices Xb ([32, 3])
down the model.layers list one layer at a time until the final output ([32, 27]) comes back out.


Step-by-Step Flow of logits = model(Xb)

1. model(Xb) enters Sequential.__call__(self, x):
    x starts as Xb with shape [32, 3] (32 training rows, each holding 3 integer character IDs).
2. Loop iteration 0 — Embedding ([32, 3] -> [32, 3, 10]):
    Calls Embedding.__call__(x) (IX = x).
    Looks up each integer ID in self.weight ([27, 10]),
    producing a 3D tensor of shape [32, 3, 10].
3. Loop iteration 1 — Flatten ([32, 3, 10] -> [32, 30]):
    Calls Flatten.__call__(x).
    Reshapes each example's 3 vectors of length 10 into one flat row of 30 numbers: [32, 30].
4. Loop iteration 2 — Linear(30, 200, bias=False) ([32, 30] -> [32, 200]):
    Calls Linear.__call__(x).
    # matrix multiplication
    Multiplies x @ self.weight ([32, 30] @ [30, 200]),
    producing [32, 200] (no bias added since bias=False).
5. Loop iteration 3 — BatchNorm1d(200) ([32, 200] -> [32, 200]):
    Calls BatchNorm1d.__call__(x).
    Normalizes across the batch (mean=0, var=1),
    scales by gamma, shifts by beta,
    and updates running_mean and running_var during training.
    Shape stays [32, 200].
6. Loop iteration 4 — Tanh() ([32, 200] -> [32, 200]):
    Calls Tanh.__call__(x).
    Applies torch.tanh(x) element-wise so every number sits between -1 and 1.
    Shape stays [32, 200].
7. Loop iteration 5 — Linear(200, 27) ([32, 200] -> [32, 27]):
    Calls Linear.__call__(x).
    Computes x @ self.weight + self.bias ([32, 200] @ [200, 27] + [27]), giving raw unnormalized scores (logits) of shape [32, 27]—one score for each of the 27 possible next characters per example.
8. Sequential.__call__ saves self.out = x and returns logits ([32, 27]) to F.cross_entropy(logits, Yb).
    Shape Summary Across the PipelinePlaintextXb [32, 3]

  -> Embedding  [32, 3, 10]
  -> Flatten    [32, 30]
  -> Linear     [32, 200]
  -> BatchNorm  [32, 200]
  -> Tanh       [32, 200]
  -> Linear     [32, 27]   (logits)
"""
        # forward pass
        logits = model(Xb)
        loss = F.cross_entropy(logits, Yb)  # loss function

        # backward pass
        for p in parameters:
            p.grad = None
        loss.backward()

        # update: simple SGD
        lr = 0.1 if i < 150000 else 0.01  # step learning rate decay
        for p in parameters:
            assert p.grad is not None
            p.data += -lr * p.grad

        # track stats
        if i % 10000 == 0:  # print every once in a while
            print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
        lossi.append(loss.log10().item())

        # if i > 10000:
        #     break

# --------------------------------------------------------------------------------------------------------------------
# 6. Evaluation Mode: Freezing BatchNorm Running Statistics
# --------------------------------------------------------------------------------------------------------------------

# put layers into eval mode (needed for batchnorm especially)
for layer in model.layers:
    if isinstance(layer, BatchNorm1d):
        layer.training = False

# --------------------------------------------------------------------------------------------------------------------
# 7. Evaluation: Computing Loss on Train and Validation Splits
# --------------------------------------------------------------------------------------------------------------------


# evaluate the loss
@torch.no_grad()  # this decorator disables gradient tracking inside pytorch
def split_loss(split):
    x, y = {
        "train": (Xtr, Ytr),
        "val": (Xdev, Ydev),
        "test": (Xte, Yte),
    }[split]
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    print(f"{split} loss: {loss.item():.4f}")


if EVAL:
    split_loss("train")
    split_loss("val")

# --------------------------------------------------------------------------------------------------------------------
# 8. Autoregressive Sampling: Generating New Names
# --------------------------------------------------------------------------------------------------------------------

if SAMPLE:
    # sample from the model
    print("\nGenerated names:")
    for _ in range(20):
        out = []
        context = [0] * block_size  # initialize with all ...
        while True:
            # forward pass the neural net
            logits = model(torch.tensor([context]))
            probs = F.softmax(logits, dim=1)
            # sample from the distribution
            ix = torch.multinomial(probs, num_samples=1).item()
            # shift the context window and track the samples
            context = context[1:] + [ix]
            out.append(ix)
            # if we sample the special '.' token, break
            if ix == 0:
                break

        print("".join(itos[i] for i in out))  # decode and print the generated word


# --------------------------------------------------------------------------------------------------------------------
# 9. Loss Curve Diagnostic Plotting
# --------------------------------------------------------------------------------------------------------------------

"""
previously the graph
"""


if PLOT and len(lossi) > 0:
    plt.figure(figsize=(10, 4))
    # If trained with enough steps, average consecutive 1000 steps to smooth out minibatch noise
    if len(lossi) >= 1000:
        # Truncate to the nearest multiple of 1000 so .view(-1, 1000) always divides evenly
        n_windows = len(lossi) // 1000
        smoothed_loss = torch.tensor(lossi[: n_windows * 1000]).view(-1, 1000).mean(1)
        plt.plot(smoothed_loss)
        plt.title("Training Loss (smoothed over 1,000-step windows)")
        plt.xlabel("Window (x 1,000 steps)")
    else:
        plt.plot(lossi)
        plt.title("Training Loss")
        plt.xlabel("Step")
    plt.ylabel("log10(loss)")

    save_path = plots_dir / "loss_curve.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved to: {save_path}")

print(torch.tensor(lossi).shape)

# --------------------------------------------------------------------------------------------------
# shape of each layer
# --------------------------------------------------------------------------------------------------
for layer in model.layers:
    print(layer.__class__.__name__, ":", tuple(layer.out.shape))


# --------------------------------------------------------------------------------------------------
# 10. Adjusting according to the aim_network.png image
# --------------------------------------------------------------------------------------------------

"""
NOTE: look at aim_network.png for reference


by looking at the image
we're basically taking two characters and fuse them into one (bigrams as they say)
then you take those bigrams and fuse them further


we will be changing the block_size to 8

The big idea in this step is progressive fusion instead of dumping all 8 context characters into one giant hidden layer at once.

Previously, with block_size = 3, all 3 characters were flattened into one row of 30 numbers
and fed straight into Linear(30, 200).
With block_size = 8, flattening everything at once into [B, 80]
makes the first hidden layer squash all 8 characters together in one shot.
"""

"""
NOTE: matrix multiplication

print(model.layers[0].out.shape) # output of Embedding layer
# Output: torch.Size([4, 8, 10])

print(model.layers[1].out.shape) # output of Flatten layer
# Output: torch.Size([4, 80])

print(model.layers[2].out.shape) # output of Linear layer
# Output: torch.Size([4, 200])

print((torch.randn(4, 5, 6, 80) @ torch.randn(80, 200) + torch.randn(200)).shape)
# Output: torch.Size([4, 5, 6, 200])

These dimensions can be changed only the ending and the starting dimension matters
in matrix multiplication


print((torch.randn(4, 80) @ torch.randn(80, 200) + torch.randn(200)).shape)
# Output: torch.Size([4, 200])

print((torch.randn(4, 5, 80) @ torch.randn(80, 200) + torch.randn(200)).shape)
# Output: torch.Size([4, 5, 200])

#-------------------------------------------------------------------------------------------------

Only two characters should come in to the first layer

This will be the form of input according to the network image
# (1 2) (3 4) (5 6) (7 8)

According to this

(torch.randn(4, 4, 20) @ torch.randn(80, 200) + torch.randn(200)).shape
4 groups of 2, each of 10 dimensional vector



# (1 2) (3 4) (5 6) (7 8)

"""

# the dimensions are just an example here, they will be replaced by a variable
e = torch.randn(
    4, 8, 10
)  # goal: we want this to be (4, 4, 20) where consecutive 10-d vectors get concatenated
# print(e.view(4,-1).shape)
# e[:, ::2, :]
# all elements from 4, all even elements from 8, all elements from last dimension 10

explicit = torch.cat([e[:, ::2, :], e[:, 1::2, :]], dim=2)
(e.view(4, 4, 20) == explicit).all()  # they will be equal, the output will be True
