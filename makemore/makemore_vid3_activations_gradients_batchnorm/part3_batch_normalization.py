"""
PART 3: Batch Normalization
Video: TODO(user): timestamp link
Reading order: part1 -> part2 -> part3 -> part4 -> part5
Builds on: part2_kaiming_init.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

import random
from pathlib import Path

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------
# why batch normalization
# --------------------------------------------------------------------------------------------------

"""
all the hassle that we went through with W1 (calculating the gain by hand) matters much less nowadays
(a careful init still helps, but the network is much less sensitive to it)

instead we use batch normalization
"""

"""
usually batch normalization layers come right after multiplications
for eg: a linear layer or a convolutional layer
"""


"""
we don't want 'hpreact' to be too big cuz then the tanh graph saturates
we also don't want them to be too small cuz then the tanh is not really doing anything

we want them to be gaussian: zero mean and 'one' standard deviation
    at least at initialization


what batch normalization does is,
    if you want the hidden states to be roughly gaussian
    then why don't you take the states and normalize them to be gaussian
"""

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

# 182625 in this case
# xtr: torch.Size([total no. of examples created from 80% of names, block_size])
# ytr: torch.Size([each entry is a single integer representing the true next character that follows 3-character context in xtr[i]])
Xtr, Ytr = build_dataset(shuffled_words[:n1])
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])
Xte, Yte = build_dataset(shuffled_words[n2:])

# --------------------------------------------------------------------------------------------------
# 3. Model parameters initialization
# --------------------------------------------------------------------------------------------------

n_embd = 10  # embedding dimensions for each character
n_hidden = 200  # number of neurons in the hidden layer
batch_size = 32  # number of examples in one mini-batch

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
C = torch.randn((vocab_size, n_embd), generator=g)  # embeddings

# Kaiming init scale: (5/3) / sqrt(fan_in) for tanh
W1 = (
    torch.randn((n_embd * block_size, n_hidden), generator=g)
    * (5 / 3)
    / ((n_embd * block_size) ** 0.5)
)
b1 = torch.randn(n_hidden, generator=g) * 0.01

# Output layer: scaled down so initial logits are near zero
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01
b2 = torch.randn(vocab_size, generator=g) * 0

# (the batch norm parameters bngain and bnbias are created further down, where we explain them,
#  and the list of all the parameters is built right after that)

# --------------------------------------------------------------------------------------------------
# EXPLANATION OF STANDARD DEVIATION
# --------------------------------------------------------------------------------------------------

"""
Why Standard Deviation Matters for hpreact and tanh

Before torch.tanh(hpreact) runs, hpreact is just a bunch of raw numbers.
Their spread (standard deviation) decides where tanh operates:

    1. Standard deviation is too big (e.g., 5 or 15):
        - Lots of numbers in hpreact land way out in the tails (> 3 or < -3).
        - On tanh, those far-out values flatten near +1 or -1,
            where the slope (gradient) is nearly 0 — neurons stop learning well ("saturation").

    2. Standard deviation is too small (e.g., 0.01):
        - Almost every number in hpreact sits right near 0.
        - On tanh, a tiny region near 0 acts almost like a straight line instead of using its curved non-linear shape.

    3. Standard deviation around 1 (with mean around 0):
        - Numbers stay in a healthy, active range where tanh bends smoothly and gradients stay alive.
"""

# --------------------------------------------------------------------------------------------------
# Normalizing hpreact on one mini-batch
# --------------------------------------------------------------------------------------------------

"""
hpreact.mean(0, keepdim=True)
    finds the center (average) of each of the 200 columns across the 32 batch rows.

hpreact.std(0, keepdim=True)
    finds how wide the spread is around that center for each of those 200 columns.

Normalizing (subtracting the mean and dividing by the standard deviation — the core idea behind Batch Normalization)
centers the numbers around 0 with a spread of 1, keeping hpreact well-behaved before tanh.

"""

# Run one single mini-batch forward pass to inspect hpreact without training
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]
emb = C[Xb]
embcat = emb.view(emb.shape[0], -1)
hpreact = embcat @ W1 + b1

# print(hpreact.shape)  # [32,200]
# print(hpreact.mean(0, keepdim=True).shape)  # calculating across the 0th dimension, [1,200]

# calculates how spread out each of the 200 neuron pre-activations is across the 32 examples in the batch
# print(hpreact.std(0, keepdim=True))

# subtract the mean and divide by the standard deviation (not by the mean!)
hpreact = (hpreact - hpreact.mean(0, keepdim=True)) / (
    hpreact.std(0, keepdim=True) + 1e-5
)

"""
we are basically normalizing the batches (32 examples in this case)
every single neuron and its firing rate will be exactly unit gaussian on this batch (mean 0, std 1)
"""
# print(hpreact.mean(0, keepdim=True)[0, :5])  # the means of the first 5 neurons: about 0
# print(hpreact.std(0, keepdim=True)[0, :5])  # and their standard deviations: 1


# --------------------------------------------------------------------------------------------------
# The idea of scale and shift
# --------------------------------------------------------------------------------------------------

"""
we will be taking the normalized inputs and scaling them by some gain
and offsetting them by some bias
"""

"""
The Gist

Normalizing hpreact by subtracting its mean
and dividing by its standard deviation forces every neuron
to have mean 0 and spread (standard deviation) 1, which is great for stability,
except it could force a neuron to stay centered around 0
even when that neuron wants to fire strongly or shift its threshold.

Scaling (bngain) and shifting (bnbias)
give the network back the freedom to choose the best spread and center for each neuron during training,
while still starting out clean (bngain = 1, bnbias = 0).

---

Every piece explained simply

1. The normalization part ((hpreact - mean) / std):
    - Centers each neuron's pre-activations around 0 and scales the spread to 1.
    - That stops wild values from blowing up or flattening tanh right away.

2. Why normalization alone can be too restrictive:
    - Suppose a neuron needs to be pushed past tanh's middle region
      (for example, to act more like a sharp switch or fire only when a specific pattern appears).
    - If you always force mean 0 and spread 1,
      you take away the network's ability to adjust how "loud" or shifted each neuron's pre-activation is.

3. bngain (the scale / multiplier):
    - Starts at 1 (torch.ones((1, n_hidden))), so at step 0 it changes nothing.
    - During training, if a neuron benefits from wider or narrower spread before tanh,
      bngain can learn to scale it up or down.

4. bnbias (the shift / offset):
    - Starts at 0 (torch.zeros((1, n_hidden))), so at step 0 it adds nothing.
    - During training, bnbias can shift the center left or right, doing the job a regular bias would do,
      while keeping the batch-normalized math clean.

---

How it all clicks together

1. (hpreact - hpreact.mean(0, keepdim=True)) / hpreact.std(0, keepdim=True) puts every neuron on a clean,
   standard scale (mean 0, std 1).

2. Multiplying by bngain and adding bnbias lets the model learn
   the exact gain and shift each neuron needs as training progresses.

3. Starting with bngain = 1 and bnbias = 0
   means you begin right at the clean normalized baseline and let gradient descent adjust them if helpful.
"""

# --------------------------------------------------------------------------------------------------
# Why normalization alone can be too restrictive
# --------------------------------------------------------------------------------------------------

"""

### The Gist

**"Loudness" (spread)** is how big or wide a neuron's numbers are before `tanh`.
**"Shifted" (center)** is which number sits in the middle of those values.

If you **only** normalize (`(x - mean) / std`),
you **lock** every neuron's center at `0` and its spread at `1`.
Adding `bngain` and `bnbias` unlocks those dials again so the network can **learn** the exact center and spread each neuron needs.

---

### What "Loud" and "Shifted" Mean in Plain Words

* **Shifted (where the center sits):**
* Normalizing forces the average of a neuron's pre-activations to be **`0`**.
* Sometimes a neuron works better when its center is shifted—say above `0`
    or below `0`—so it reacts differently to positive vs. negative inputs.
* `bnbias` lets the network **slide that center** left or right during training.


* **"Loud" (how big the spread is):**
* Think of "loud" as **volume / strength** of the pre-activation numbers before `tanh`.
* Normalizing forces the standard deviation (spread) to be **`1`**.
* A small spread (`bngain < 1`) keeps numbers near `0`, where `tanh` acts gentle and almost linear.
    A larger spread (`bngain > 1`) pushes numbers further out on the `tanh` curve so the neuron reacts more strongly.
* `bngain` lets the network **turn that volume up or down** during training.



---

### Why Locking Them Alone Can Be a Problem

1. Suppose you normalize `hpreact` and **stop there** (no `bngain`, no `bnbias`).
2. Every neuron is forced to have **mean `0**` and **standard deviation `1**` on every single batch.
3. Even if a neuron would get lower loss by having a wider spread or a shifted center,
    it **cannot** change its mean away from `0` or its std away from `1` through normalization.
4. Adding `bngain` (starts at `1`) and `bnbias` (starts at `0`) gives you **both**:
    * A clean, safe starting point at step `0`.
    * Full freedom for gradient descent to adjust the scale (`bngain`) and shift (`bnbias`) as training goes on.

---

### How It All Clicks Together

1. Subtracting the mean and dividing by the standard deviation puts every neuron on a **standard scale** (mean `0`, std `1`).
2. Multiplying by `bngain` lets the network **adjust how wide/strong ("loud")** the spread is.
3. Adding `bnbias` lets the network **adjust where the center sits ("shifted")**.

"""

# batchnorm learnable parameters (scale and shift)
bngain = torch.ones((1, n_hidden))
bnbias = torch.zeros((1, n_hidden))

# the full batch normalization, applied to the raw pre-activation of the same batch
# (at the start bngain = 1 and bnbias = 0, so this gives the same numbers as the plain normalization above)
hpreact = embcat @ W1 + b1
hpreact = (
    bngain
    * (hpreact - hpreact.mean(0, keepdim=True))
    / (hpreact.std(0, keepdim=True) + 1e-5)
    + bnbias
)

# --------------------------------------------------------------------------------------------------
# Why the original bias b1 is useless when batch norm is used
# --------------------------------------------------------------------------------------------------

"""
the original biases b1, are now being useless
cuz the new bnmeani and bnstdi are now present
so whatever b1 bias we add
will anyway be subtracted in bnmeani:
    hpreact = bngain * (hpreact - bnmeani) / bnstdi + bnbias

instead, bnbias takes over

Bonus detail: once you normalize hpreact by subtracting hpreact.mean(0, keepdim=True),
any old bias b1 inside embcat @ W1 + b1 gets subtracted right back out!
So bnbias takes over as the bias for that layer, and b1 isn't even needed there.
Its gradient will be exactly 0, so it just sits there unused.
Therefore we drop b1: hpreact = embcat @ W1
"""

# build the list of all parameters (b1 is dropped because bnbias handles the shift)
parameters = [C, W1, W2, b2, bngain, bnbias]
for p in parameters:
    p.requires_grad = True

# --------------------------------------------------------------------------------------------------
# Running buffers for Batch Normalization
# --------------------------------------------------------------------------------------------------

bnmean_running = torch.zeros((1, n_hidden))
bnstd_running = torch.ones((1, n_hidden))

"""
During training, the model computes the average (`bnmeani`) and spread (`bnstdi`) of each tiny 32-row batch.
Because 32 examples is small, those numbers jump around from step to step.

`bnmean_running` and `bnstd_running` keep a **smooth running average** of those numbers
across training so you have steady values ready when testing or predicting on new data.

---

* **`bnmean_running`:** Smooth running average of the batch means (`bnmeani`).
* **`bnstd_running`:** Smooth running average of the batch standard deviations (`bnstdi`).

* **The `0.999` and `0.001` rule:**
    Every step keeps `99.9%` of the old running value and mixes in only `0.1%`
    of the new batch's value—so one weird batch won't ruin the estimate.

* **Why we need them:**
    When predicting on a single input or checking validation loss,
    you don't want random batch noise—you use the smooth running values instead.
"""

# --------------------------------------------------------------------------------------------------
# 4. Training loop (with batch normalization)
# --------------------------------------------------------------------------------------------------

# same optimization as last time
max_steps = 200000
lossi = []  # lossi stores the base-10 logarithm of the cross-entropy loss

train_model = False  # set to True to train (200,000 steps, takes a few minutes)

if train_model:
    for i in range(max_steps):
        # minibatch construct

        # ix: it is a 1D tensor of randomly chosen row indices used to grab a mini-batch of examples from the dataset
        # Xtr.shape[0]: give size of the 0th dimension (the number of rows), 182625 in this case
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
        # ix.shape: torch.Size([32]), cuz batch_size is 32
        # each of these 32 numbers is a randomly chosen row index b/w 0 and 182624

        # Xb is input
        # Yb is the target
        Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y
        # Xb.shape: torch.Size([32, 3]) - 32 examples, each having 3 context characters (integers 0 to 26)
        # Yb.shape: torch.Size([32]) - 32 target character integers

        # forward pass
        emb = C[Xb]  # embed the characters into vectors
        embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors

        # linear layer
        hpreact = embcat @ W1  # + b1  # hidden layer pre-activation

        # batch normalization (normalize, then scale and shift) layer
        # hpreact = bngain * (hpreact - hpreact.mean(0, keepdim=True)) / hpreact.std(0, keepdim=True) + bnbias
        bnmeani = hpreact.mean(0, keepdim=True)  # current mini-batch mean
        bnstdi = hpreact.std(0, keepdim=True)  # current mini-batch standard deviation
        hpreact = bngain * (hpreact - bnmeani) / (bnstdi + 1e-5) + bnbias
        with torch.no_grad():
            bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
            bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi

        # non-linearity
        h = torch.tanh(hpreact)  # hidden layer
        logits = h @ W2 + b2  # output layer
        loss = F.cross_entropy(logits, Yb)  # loss function

        # backward pass
        for p in parameters:
            p.grad = None
        loss.backward()

        # update
        lr = 0.1 if i < 100000 else 0.01  # step learning rate decay
        for p in parameters:
            p.data += -lr * p.grad

        # track stats
        if i % 10000 == 0:  # print every once in a while
            print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
        lossi.append(loss.log10().item())

# --------------------------------------------------------------------------------------------------
# 5. Evaluation: loss on train and dev splits & how we get bnmean and bnstd
# --------------------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------------------
# 5. Evaluation: Getting bnmean and bnstd for inference
# --------------------------------------------------------------------------------------------------

# Approach 1: Post-training calibration over the entire training set
# (How Karpathy first introduced it before moving to running averages)
# At test time, we might only pass a single example (batch size = 1), so we cannot compute a batch mean/std.
# Solution: Freeze the trained weights, pass the whole training set (Xtr) through once,
# and calculate the exact fixed mean and std across all 182,000 examples:

with torch.no_grad():
    # pass the training set through
    emb = C[Xtr]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1
    # measure the mean/std over the entire training set
    bnmean = hpreact.mean(0, keepdim=True)
    bnstd = hpreact.std(0, keepdim=True)

"""
At test time, we would then use these fixed values permanently:
hpreact = bngain * (hpreact - bnmean) / bnstd + bnbias
"""

# --------------------------------------------------------------------------------------------------
# Approach 2: Tracking running mean and std during training (The cleaner approach)
# --------------------------------------------------------------------------------------------------

"""
Instead of doing an extra pass over Xtr after training, we can estimate bnmean and bnstd
on the fly during the training loop using an Exponential Moving Average (EMA):

    bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
    bnstd_running  = 0.999 * bnstd_running  + 0.001 * bnstdi

- Over 200,000 steps, bnmean_running converges to almost the exact same values as the full-dataset bnmean.
- This eliminates the need for Approach 1 entirely.
- At test/evaluation time, we use:
    hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5) + bnbias

Why + 1e-5 (epsilon)?
In the original BatchNorm paper, a tiny constant epsilon (1e-5) is added in the denominator
to prevent division by zero in case a neuron's standard deviation ever becomes zero.
"""


@torch.no_grad()  # disables gradient tracking for evaluation
def split_loss(split):
    x, y = {
        "train": (Xtr, Ytr),
        "val": (Xdev, Ydev),
        "test": (Xte, Yte),
    }[split]
    emb = C[x]  # (N, block_size, n_embd)
    embcat = emb.view(emb.shape[0], -1)  # concat into (N, block_size * n_embd)
    hpreact = embcat @ W1
    hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + 1e-5) + bnbias
    h = torch.tanh(hpreact)  # (N, n_hidden)
    logits = h @ W2 + b2  # (N, vocab_size)
    loss = F.cross_entropy(logits, y)
    print(split, f"{loss.item():.4f}")


# split_loss('train')
# split_loss('val')


# --------------------------------------------------------------------------------------------------
# Why Batch Normalization works & its "terrible cost" (regularization side-effect)
# --------------------------------------------------------------------------------------------------

"""
1. Where BatchNorm really shines:
   In our shallow 1-hidden-layer network, manual Kaiming init was already good enough, so BatchNorm
   doesn't drop loss dramatically. But in deep networks (10, 50, 100 layers), activations easily
   explode or vanish across layers. Placing BatchNorm after linear/conv layers keeps activation
   distributions stable throughout deep models without requiring delicate manual weight tuning.

2. The "coupling" of examples in a batch:
   In a normal layer, example x1 is processed completely independently of example x2.
   With BatchNorm, every example in a mini-batch is normalized using that batch's mean and std.
   This means the hidden state for example x1 is no longer a function of x1 alone—it is mathematically
   coupled to the other 31 random examples that happened to be in the same batch!

3. Why this creates "jitter" (noise):
   Because mini-batches are sampled randomly on every iteration, example x1 is grouped with a different
   set of 31 examples every time it is seen. The fluctuating batch statistics wiggle (jitter) x1's
   activations randomly up and down throughout training.

4. The accidental benefit (Regularization):
   This random jitter acts like synthetic noise injected into the network (similar to Dropout).
   It prevents the network from memorizing exact values or overfitting to specific training examples,
   forcing it to learn robust features that generalize better to unseen data.

5. Why modern models (Transformers/GPT) avoid BatchNorm:
   Even though the regularization is helpful, the coupling is an architectural headache:
   - Batch size affects model behavior (small batch = extreme noise, large batch = weak noise).
   - Evaluating a single sample requires tracking running statistics.
   Modern architectures prefer LayerNorm or RMSNorm, which normalize across each individual example's
   features instead of across the batch, avoiding the coupling entirely.
"""
