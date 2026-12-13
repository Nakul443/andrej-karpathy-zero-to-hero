"""
PART 1: Tanh Saturation and Dead Neurons
Video: TODO(user): timestamp link
Reading order: part1 -> part2 -> part3 -> part4 -> part5
Builds on: makemore_vid2_mlp
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# makemore, video 3: looking INSIDE the hidden layer.
#
# Goal of this file: find out why the hidden layer of our MLP starts training in a bad state
# (tanh outputs stuck at -1 or 1), and fix it by scaling down the initial W1 and b1.
#
# Flow of this file:
#   1-3. data, splits, parameters (same as before)
#   4.   forward pass on one mini-batch, keeping hpreact and h so we can look at them
#   5.   numbers: how many tanh outputs are stuck at -1 or 1 ("saturated")?
#   6.   pictures: histograms and a saturation map
#   7.   explanations: why saturation is a problem
#   8.   the fix: scale W1 and b1 down, run the same checks again, compare

plots_dir = Path(__file__).resolve().parent  # plots are saved next to this file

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
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])  # not used in this file yet
Xte, Yte = build_dataset(shuffled_words[n2:])  # not used in this file yet

# --------------------------------------------------------------------------------------------------
# 3. Model parameters initialization
# --------------------------------------------------------------------------------------------------

n_embd = 10  # embedding dimensions for each character
n_hidden = 200  # number of neurons in the hidden layer
fan_in = n_embd * block_size  # how many numbers go into each hidden neuron: 3 x 10 = 30


def init_params(w1_scale=1.0, b1_scale=1.0):
    # same seed every time, so "before" and "after" use exactly the same random numbers (just scaled differently)
    g = torch.Generator().manual_seed(2147483647)
    C = torch.randn((vocab_size, n_embd), generator=g)

    # W1 and b1: with the default scales (1.0) these are standard random normal numbers,
    # without proper scaling. That is the "before" version, and the source of our problem.
    W1 = torch.randn((fan_in, n_hidden), generator=g) * w1_scale
    b1 = torch.randn(n_hidden, generator=g) * b1_scale

    # output layer, with the fix from video 2: small W2 and zero b2
    W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01
    b2 = torch.randn(vocab_size, generator=g) * 0

    parameters = [C, W1, b1, W2, b2]
    for p in parameters:
        p.requires_grad = True
    return parameters


# --------------------------------------------------------------------------------------------------
# 4. Forward pass on a mini-batch to inspect hidden layer activations (h)
# --------------------------------------------------------------------------------------------------

# Taking ONE fixed batch of 32 examples, so that before/after are compared on the same data
batch_size = 32
gb = torch.Generator().manual_seed(2147483647)
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=gb)
Xb, Yb = Xtr[ix], Ytr[ix]


def hidden_forward(parameters, Xb, Yb):
    C, W1, b1, W2, b2 = parameters
    with (
        torch.no_grad()
    ):  # we are only looking, not training, so no gradients are needed
        emb = C[Xb]  # embed the characters into vectors: shape (32, 3, 10)
        embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors: shape (32, 30)

        # Pre-activation: the linear combination BEFORE it goes into tanh
        hpreact = embcat @ W1 + b1  # shape: (32, 200)

        # Hidden layer activation: passing the pre-activations through tanh
        h = torch.tanh(hpreact)  # shape: (32, 200)

        logits = h @ W2 + b2  # output layer logits: shape (32, 27)
        loss = F.cross_entropy(logits, Yb)
    return hpreact, h, loss


# --------------------------------------------------------------------------------------------------
# 5. Diagnosing tanh saturation & dead neurons
# --------------------------------------------------------------------------------------------------


def print_diagnostics(hpreact, h, loss, tag):
    print(f"=== INSPECTING HIDDEN LAYER ACTIVATIONS ({tag}) ===")
    print("loss on this batch:", loss.item())
    print("h shape:", h.shape)
    print("hpreact mean:", hpreact.mean().item(), "std:", hpreact.std().item())
    print("h mean:", h.mean().item(), "std:", h.std().item())

    # Saturated = |h| > 0.99, which means the tanh output is in its flat tail (stuck near -1 or 1).
    # In the saturation map below, these show up as WHITE.
    # A lot of white means a lot of tanh units are in the flat region,
    # where the backward gradient is almost completely destroyed (see the explanations further down).
    saturated_fraction = (h.abs() > 0.99).float().mean().item()
    print(
        f"Fraction of saturated activations (|h| > 0.99): {saturated_fraction * 100:.2f}%"
    )

    # Dead neuron check: a neuron is dead (for this batch) if EVERY example in the batch has |h| > 0.99,
    # i.e. its whole column in the saturation map is white.
    # Because tanh'(x) = 1 - t^2 (t = tanh(x)), if |t| is about 1 the gradient is about 0.
    # If this holds for all examples, almost no gradient flows back through this neuron,
    # so its weights hardly ever change and it can't learn or recover.
    dead_neurons = (h.abs() > 0.99).all(dim=0).sum().item()
    print(
        f"Number of completely dead neurons in this batch: {dead_neurons} / {n_hidden}"
    )
    return saturated_fraction


# --------------------------------------------------------------------------------------------------
# 6. Visualizations (saved to disk so you can inspect them)
# --------------------------------------------------------------------------------------------------


def save_plots(hpreact, h, tag):
    # Plot 1: histogram of pre-activations vs post-tanh activations
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(hpreact.view(-1).tolist(), bins=50, density=True)
    plt.title("hpreact distribution (inputs to tanh)")
    plt.xlabel("value")
    plt.ylabel("density")

    plt.subplot(1, 2, 2)
    plt.hist(h.view(-1).tolist(), bins=50, density=True)
    plt.title("h distribution (output of tanh)")
    plt.xlabel("value")
    plt.ylabel("density")

    plt.tight_layout()
    plt.savefig(plots_dir / f"tanh_histograms_{tag}.png", bbox_inches="tight")
    print(f"Saved histogram plot to: {plots_dir / f'tanh_histograms_{tag}.png'}")
    plt.close()

    # Plot 2: saturation map (white = |h| > 0.99 = saturated tail, black = active region with a healthy gradient)
    # rows = the 32 examples in the batch, columns = the 200 neurons
    # If a whole column is white, that neuron is dead across all examples in the batch
    plt.figure(figsize=(20, 5))
    plt.imshow(h.abs() > 0.99, cmap="gray", interpolation="nearest")
    plt.title("Saturation Map (White: |h| > 0.99 saturated tail; Black: active region)")
    plt.xlabel("Neuron index (0 to 199)")
    plt.ylabel("Batch example index (0 to 31)")
    plt.savefig(plots_dir / f"tanh_saturation_map_{tag}.png", bbox_inches="tight")
    print(f"Saved saturation map to: {plots_dir / f'tanh_saturation_map_{tag}.png'}")
    plt.close()


# the "before" version: standard random normal W1 and b1
parameters = init_params()
hpreact, h, loss = hidden_forward(parameters, Xb, Yb)
sat_before = print_diagnostics(hpreact, h, loss, "before")
save_plots(hpreact, h, "before")

# --------------------------------------------------------------------------------------------------
# 7. Explanations
# --------------------------------------------------------------------------------------------------

"""
in the previous part (makemore_vid2)
we reduced the initial loss by multiplying W2 by 0.01 and b2 by 0
and with that got rid of the hockey stick kind of graph
which is a good thing because we are not spending the first iterations trying to squash the weights
the weights are already small, so the first iterations can be used to train the model instead

but there is still a problem
the problem is in the values of h, the activations of the hidden layer

if you print the tensor h
you will see that many of its elements are either 1 or -1
tanh squashes any number into the range between -1 and 1,
and our hpreact numbers are so big that most of them get squashed all the way to the ends

(notice that the loss itself looks fine, about 3.3 either way.
That is because W2 is tiny, so the logits are close to 0 no matter what h looks like.
The loss can't show us that the hidden layer is in a bad state, which is why we look inside it)
"""

"""
why is hpreact so big?
    hpreact = embcat @ W1 + b1
    every hpreact number is a sum of 30 products (30 numbers in embcat, each multiplied by a weight)
    the embcat numbers and the weights are random normal numbers, so each product has a spread of about 1
    when you add up 30 random numbers like that, the spread grows to about sqrt(30) = 5.5
    (we measured about 5.2)
    tanh is already above 0.99 when its input is bigger than about 2.65 (or smaller than -2.65)
    with a spread of 5, a lot of the hpreact values are past that point (we measured 61%)
"""

"""
if you plot the histogram of 'h' and the histogram of hpreact (before applying tanh)
you will see that hpreact is wide (spread from about -15 to +15)
and h has big piles of values at exactly -1 and +1

go back to the micrograd lecture and see how we implemented tanh
we used:
    def tanh(self):
        # implementation of the tanh activation function: tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, _children=(self,), _op="tanh", label=f"tanh({self.label})")

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward  # we want to store the function
        return out


what if you plug in t = 1? we are multiplying out.grad with 0

which makes sense if you think about it
we are already on the flat line at the top of tanh because the input is so big
so changing the input a little won't change the output
so there is no impact on the loss

so the weights and biases feeding this neuron don't impact the loss
because the output of the tanh unit is in the flat region
(they get a gradient of about 0, so they barely get updated)

when t = 0, the local gradient is 1 - 0 = 1, so out.grad passes through unchanged
tanh is at its steepest here, so this is where a neuron learns best

so the gradient flowing back through tanh can only get smaller (1 - t**2 is never bigger than 1)
and how much smaller depends on how far into the flat tail you are,
it shrinks with the square of t:

    input x     t = tanh(x)     1 - t**2  (what out.grad is multiplied by)
       0           0.00            1.00
       1           0.76            0.42
       2           0.96            0.07
       3           0.995           0.01
       5           0.9999          0.0002
"""


# --------------------------------------------------------------------------------------------------
# dead neurons: the problem with ReLU (and how tanh is different)
# --------------------------------------------------------------------------------------------------

"""
ReLU(x) = max(0, x): for x < 0 the output is exactly 0 AND the gradient is exactly 0.
so if a ReLU neuron's pre-activation is negative for every example, it is dead for good:
zero output, zero gradient, no weight update, ever.

dead neurons can also appear during optimization, not just at initialization
if the learning rate is too high, a neuron gets hit with a huge gradient update
and it gets knocked off the data manifold: its weights and bias change so much that
from then on no example in the data ever activates it
and since it never activates, it never gets a gradient to fix itself
imagine it kind of like permanent brain damage

(data manifold = the region of input space where the real data actually lives.
a neuron only learns from the examples that activate it, so a neuron whose active region
no longer overlaps with where the real data is gets no more training.)

tanh is less abrupt: as the input moves into the flat tail, the gradient shrinks smoothly
(0.07 at input 2, 0.0002 at input 5), so the neuron learns slower and slower
but if the input gets far enough (about 10 or more in float32) the gradient becomes exactly 0,
so a tanh neuron can die too, just more gradually than a ReLU one
"""


# --------------------------------------------------------------------------------------------------
# 8. Fixing the saturated tanh
# --------------------------------------------------------------------------------------------------

"""
hpreact is too far from zero (its std is about 5, and we want it to be about 1)
so we want the pre-activation to be closer to zero
very similar to what we did with the logits

we multiply W1 by 0.2 and b1 by 0.01 to squash the initial weights
(W1 matters most: it is the big sum of 30 terms. b1 is just one number added at the end)

and you'll expect much much less white in the saturation map
"""

parameters = init_params(w1_scale=0.2, b1_scale=0.01)
hpreact, h, loss = hidden_forward(parameters, Xb, Yb)
sat_after = print_diagnostics(hpreact, h, loss, "after")
save_plots(hpreact, h, "after")

print(
    f"saturated activations: {sat_before * 100:.1f}% before -> {sat_after * 100:.1f}% after"
)


"""

A neuron can get stuck in a state where it gives zero output and gets zero gradient.
With no gradient, its weights never change, so it never recovers.
Everything in that block is about how a neuron gets stuck like that.

## Step 1: what ReLU does

ReLU is a gate:
- If the input is positive, it passes it through: `ReLU(5) = 5`, and the gradient is 1.
- If the input is negative, it outputs 0: `ReLU(-3) = 0`, and the gradient is **exactly 0**.


## Step 2: why a zero gradient is a problem

Weights learn by `weight = weight - lr * gradient`.
If the gradient is 0, the weight doesn't move.
A neuron with a zero gradient on every example can't be taught anything.


## Step 3: a worked example

Take one neuron with one input: `out = ReLU(w·x + b)`.
Suppose the real data has `x` values of 1, 2, and 3, and the neuron starts at `w = 1, b = 0`:

```
x = 1,2,3  →  w·x + b = 1,2,3  →  out = 1,2,3   (gradient 1, it learns)
```

Now one bad batch gives a huge gradient, and with a high learning rate the update throws `b` to -50:
        EXPLANATION IN THE NEXT MULTI LINE COMMENT

```
x = 1,2,3  →  w·x + b = -49,-48,-47  →  out = 0,0,0   (gradient 0)
```

Every example is now negative, so:
- the output is 0 for all of them,
- the gradient is 0 for all of them,
- the weights get no update,
- and `b` stays at -50 **forever**.

The neuron would only switch on for `x` bigger than 50, but no real example has an `x` near 50.


## Step 4: what "data manifold" means here

It just means **where the real data lives**.
Here that's `x` between 1 and 3.
The data doesn't cover all possible numbers, only a small region.

The neuron was knocked **off the data manifold**:
its "on" region (`x > 50`) no longer overlaps with where the real data is.

## An analogy
Think of a student who only learns from the questions the teacher asks them.
If the teacher never asks them anything again, they never learn anything new, so they can't fix their mistakes.
A dead neuron is a student who is never called on. That's what "permanent brain damage" means.

## Initialization vs training

A neuron can die in two ways:
- **At initialization:** the random starting weights already make it negative for every example.
- **During training:** a huge update, usually from too high a learning rate, pushes it into that state, like the `b = -50` example.

## How tanh differs

tanh doesn't have a hard "0 for negative" rule.
When saturated, its gradient shrinks smoothly, as in the table above.
Correction: the tanh gradient is not always nonzero. At input 5 it is about 0.0002 (tiny but nonzero), but at input 10 and beyond it is exactly 0 in float32.
Untouched `hpreact` reached values around ±15, so some of those tanh units really had an exact zero gradient on those examples:

    ```python
    # tanh is less abrupt: as the input moves into the flat tail, the gradient shrinks smoothly
    # (0.07 at input 2, 0.0002 at input 5), so the neuron learns slower and slower
    # but if the input gets far enough (about 10 or more in float32) the gradient becomes exactly 0,
    # so a tanh neuron can die too, just more gradually than a ReLU one
    ```

## Why this matters for this code

This section is a **warning about what can go wrong**.
The saturated tanh problem here is the milder version of it:
lots of neurons close to stuck, not many fully dead.
Reducing the learning rate, scaling the initial weights,
and (soon) batch norm are all ways to keep neurons in the zone where gradients are alive.

"""

# --------------------------------------------------------------------------------------------------
# WHY IS 'b' THROWN OFF TO -50 or something
# --------------------------------------------------------------------------------------------------

"""
The update rule is:

```
b = b - lr * gradient
```

The size of the jump in `b` is `lr * gradient`, so a big learning rate makes a big jump.

## With numbers

Say that on one step the gradient for `b` is +0.5.
A positive gradient means "raising b raises the loss", so the update lowers `b`.

| learning rate      |     change in b     |   new b |
| 0.1 (normal)       |    0.1 * 0.5 = 0.05 |   -0.05 |
| 100 (far too high) |    100 * 0.5 = 50   | **-50** |


With a sensible learning rate, `b` barely moves, and the neuron stays near the data.
With a huge one, the same gradient throws `b` far away in a single step.

## A huge gradient does the same thing

Even with a normal learning rate, one unusual batch can produce a very large gradient:
```
lr = 0.1,  gradient = 500   →   change = 0.1 * 500 = 50
```

So the jump depends on the product of the learning rate and the gradient, and either one can be the cause.


## Why it happens: overshooting

The gradient only tells you which direction to move, based on the current spot.
It says nothing about how far it is safe to go.
A big step overshoots past the good region, into a place where `w·x + b` is negative for every example.
A ReLU neuron that lands there is dead, as in the earlier example.

## Two notes

- **-50 was a made-up number** to make the idea obvious.
    Real neurons can die from much smaller shifts.
    Anything that makes `w·x + b` negative for all examples is enough.

- **This isn't a danger in this model.**
    This model uses tanh, and a learning rate of 0.1 is in the safe range.
    The learning rate search showed this: near 1.0 the loss shot up.
    That's the same overshooting problem, just spread across the whole network.
"""


# --------------------------------------------------------------------------------------------------
# where does 0.2 come from?
# --------------------------------------------------------------------------------------------------
"""
where does 0.2 come from? we picked it by hand
there is a principled way (Kaiming init): weights = randn * gain / sqrt(fan_in)
for tanh the gain is 5/3, and fan_in = 30 here, so the scale would be (5/3) / sqrt(30) = about 0.30
we'll use that in the next part of the lecture
"""
