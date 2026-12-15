"""
PART 2: training the MLP
Video: TODO(user): timestamp link
Reading order: mlp_data.py -> part1_mlp_building_net.py -> part2_mlp_train.py
Builds on: part1_mlp_building_net.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

from pathlib import Path

import matplotlib.pyplot as plt  # for making figures
import torch
import torch.nn.functional as F
from mlp_data import Xdev, Xtr, Ydev, Ytr, block_size, itos, vocab_size

# Directory where generated plots will be saved
plots_dir = Path(__file__).resolve().parent

# Trains the same network that part1_mlp_building_net.py builds step by step, but on the full training split,
# using mini-batches. The network is packaged into small functions so nothing is written twice:
#   init_parameters()      creates the weights (C, W1, b1, W2, b2)
#   reset_parameters()     creates fresh weights and points the names C, W1, b1, W2, b2 at them
#   forward(Xb)            runs a batch of contexts through the network and returns the logits
#   backward_and_update()  one gradient descent step
#   train()                many gradient descent steps on random mini-batches (defined in the training section)

torch.manual_seed(42)  # same random mini-batches on every run

# --------------------------------------------------------------------------------------------------------------------
# 1. Define Network Architecture & Forward/Backward Functions
# --------------------------------------------------------------------------------------------------------------------

# generalized: input_dim is computed from block_size * emb_dim, and n_hidden is used instead of hardcoding 100
emb_dim = 2  # embedding dimensions
n_hidden = 100  # neurons in the hidden layer
input_dim = (
    block_size * emb_dim
)  # how many numbers go into the hidden layer for a single training example


def init_parameters():
    g = torch.Generator().manual_seed(
        2147483647
    )  # makes the random numbers the same on every run
    C = torch.randn(
        (vocab_size, emb_dim), generator=g
    )  # embedding table: vocab_size characters, each represented by emb_dim numbers
    W1 = torch.randn((input_dim, n_hidden), generator=g) * 0.2
    b1 = torch.randn(n_hidden, generator=g) * 0.01  # one bias per hidden neuron
    W2 = (
        torch.randn((n_hidden, vocab_size), generator=g) * 0.01
    )  # connects the hidden layer to each character in the vocabulary
    b2 = torch.randn(vocab_size, generator=g) * 0  # zero bias at initialization
    parameters = [C, W1, b1, W2, b2]
    for p in parameters:
        p.requires_grad = True
    return parameters


def reset_parameters():
    # uses the CURRENT emb_dim / n_hidden / input_dim, so change those first if you want a different size
    global parameters, C, W1, b1, W2, b2
    parameters = init_parameters()
    C, W1, b1, W2, b2 = parameters


# NOTE: the shape comments below use the lecture's example numbers (batch 32, block_size 3, n_hidden 100).
# Here batch_size = 128, block_size = 5 (from mlp_data.py), and emb_dim / n_hidden change later in the file.
def forward(Xb):
    # Xb: (batch_size, block_size) integers
    emb = C[Xb]  # (32, 3, 2)  (batch_size, block_size, emb_dim)
    h = torch.tanh(
        emb.view(-1, input_dim) @ W1 + b1
    )  # (32, 100)  (batch_size, n_hidden), tanh is the activation function
    # -1 means "work out the number of rows for me", so this works for any batch size
    logits = h @ W2 + b2  # (32, 27)  (batch_size, vocab_size)
    return logits


"""
we're basically nudging each parameter a small step
in the direction that reduces error
"""


def backward_and_update(loss, lr):
    # parameters = [C, W1, b1, W2, b2]

    # backward pass
    for p in parameters:
        p.grad = None  # set the gradients to zero
    loss.backward()

    # update
    with torch.no_grad():
        for p in parameters:
            assert p.grad is not None
            p -= lr * p.grad


reset_parameters()


# --------------------------------------------------------------------------------------------------------------------
# 2. Mini-Batch Training Setup
# --------------------------------------------------------------------------------------------------------------------

"""
right now we're operating on too big of a data
to reduce the load, what we will do is create random mini batches of data to operate on
"""

"""
ix = torch.randint(0, Xtr.shape[0], (32,)):
    # Instead of passing all the rows of the training set at once every step (about 182,000 rows, which is slow),
        torch.randint(0, Xtr.shape[0], (32,)) picks 32 random row indices (Xtr[ix] and Ytr[ix]) for one quick step (32 in the lecture; the code below uses batch_size = 128).
    # Faster updates, slightly noisier loss—totally normal!
"""

batch_size = 128
# number of training examples fed into the neural network
# to compute the loss and update the weights in a single step

# --------------------------------------------------------------------------------------------------------------------
# 3. Learning Rate Search (Testing 1,000 Rates from 10^-3 to 10^0)
# --------------------------------------------------------------------------------------------------------------------

"""
lrs is a 1D pytorch tensor containing exactly 1000 numbers
lrs[i] gives the i-th learning rate from the 1000-element tensor

What is the goal of using lrs[i] in the loop below?
We're not trying to train the network to be smart yet.
We're answering:
    "I don't know what learning rate to pick.
    What if I try 1,000 different learning rates, one on each step, and plot which one brings the loss down best?"
    Step 0 tests lr = 0.001
    Step 500 tests lr ≈ 0.03
    Step 999 tests lr = 1.0
"""

lre = torch.linspace(-3, 0, 1000)  # makes 1000 evenly spaced numbers from -3 to 0
lrs = (
    10**lre
)  # uses those numbers as exponents of 10, giving learning rates from 10^-3 up to 10^0
lri = []  # list that stores the learning rate exponent used at each step of the learning rate search
lossi = []  # list that stores the loss at each step ("i" is for "iteration")

for i in range(1000):  # one step per learning rate in lrs
    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,))

    # forward pass
    logits = forward(Xtr[ix])  # (32, 27)
    loss = F.cross_entropy(logits, Ytr[ix])
    # print(loss.item())

    # backward pass + update
    backward_and_update(loss, lrs[i])

    # track stats
    lri.append(
        lre[i].item()
    )  # the exponent, so the plot's x-axis is log10(learning rate)
    lossi.append(loss.item())

print(f"step 0 initial loss (LR search): {lossi[0]:.4f}")

"""
At the end of those 1,000 steps, we plot loss vs learning rate.
From that plot, we observe:
    Around 0.001: loss barely moves (too slow).
    Around 1.0: loss shoots up / explodes (too fast).
    Around 0.1: loss drops the steepest (the sweet spot!).
"""

plt.plot(lri, lossi)
plt.xlabel("learning rate exponent (lr = 10**exponent)")
plt.ylabel("loss")
plt.savefig(plots_dir / "lr_search.png", bbox_inches="tight")
print(f"Saved learning rate plot to: {plots_dir / 'lr_search.png'}")
# plt.show()


# --------------------------------------------------------------------------------------------------------------------
# 4. Learning Rate Decay: The "Why" & Scheduling Intuition
# --------------------------------------------------------------------------------------------------------------------

"""
after observing the graph (plt.plot(lri, lossi)), we can figure out a good learning rate
    we ran a range of learning rates through the dataset and looked for the best one
    we log the exponent: lre holds the exponents, and lrs = 10**lre are the learning rates

    Pick a learning rate from the plot:
        Too small: loss barely moves.
        Too big: loss bounces wildly or shoots up (nan).
        Sweet spot: right before it starts blowing up (often around 0.1 in this model).

first you find a decent learning rate with the approach above
then you start with that learning rate and you train for a while
and then at the end you do a learning rate decay:
    decay the learning rate by a factor of 10 (for example 0.1 -> 0.01) and you do a few more steps
    (a smaller learning rate fine-tunes the weights more gently)
    and then you get a trained network

    


data split: training split, dev/validation split, test split (80% / 10% / 10%, built in mlp_data.py)
    train (80%) updates the parameters, dev (10%) tunes hyperparameters, test (10%) is only for the final evaluation
"""


# ------------------------------------------------------------------------------------------------------------------------
# why did we decay the learning rate
# ------------------------------------------------------------------------------------------------------------------------

"""

Because a learning rate that is good at the start is too big at the end.

## Early in training

The weights are far from a good solution, so you want **big steps** to get down quickly.
A learning rate of 0.1 does that, which is why the learning rate search picked it.

## Late in training

You are near a good spot, and a big step now **overshoots** it.
Think of parking a car: you drive fast toward the spot, then slow down to ease into it.

On top of that, each step uses a small random mini-batch of examples.
The gradient from one mini-batch is a noisy guess of the true direction.
With a big learning rate, every noisy guess shoves the weights around,
so they keep jittering around the best spot instead of settling in it.

```
lr = 0.1   →  big, noisy steps    →  weights bounce around the bottom
lr = 0.01  →  10x smaller steps   →  the jitter shrinks, weights settle closer to the bottom
```

## What it looks like

In the loss plot, the curve is jagged,
and at the step where the learning rate drops (for example step 10000 or 60000 in these runs)
the loss makes a small downward jump and the noise shrinks.

## How we did it

In `train()`, the rate is `lr_high` until `decay_step`, then 10x smaller (`lr_low`).
The later 3-stage version steps down more gently: 0.1, then 0.03, then 0.01.
A smaller drop at a time gives the weights a smoother landing.

## The workflow from the notes

1. Find a decent learning rate (the search plot).
2. Train for a while at that rate.
3. At the end, decay it by 10x and run a few more steps.

The decay mainly fine-tunes the model at the end. The big early steps do most of the learning.

"""


# --------------------------------------------------------------------------------------------------------------------
# 5. Training Function & Baseline Model (emb_dim=2, n_hidden=100)
# --------------------------------------------------------------------------------------------------------------------


def train(steps, decay_step=None, lr_high=0.1, lr_low=0.01, schedule=None):
    # gradient descent on random mini-batches
    # supports either a 2-stage decay (decay_step) or a multi-stage schedule [(cutoff1, lr1), (cutoff2, lr2), ...]
    stepi = []  # the step number (0, 1, 2, ...), the x-axis of the loss plot
    lossi = []  # the loss at each step
    for i in range(steps):
        # minibatch construct
        ix = torch.randint(0, Xtr.shape[0], (batch_size,))

        # forward pass
        logits = forward(Xtr[ix])  # (batch_size, vocab_size)
        loss = F.cross_entropy(logits, Ytr[ix])

        if i == 0:
            print(f"initial loss at step 0: {loss.item():.4f}")

        # backward pass + update
        if schedule is not None:
            for cutoff, rate in schedule:
                if i < cutoff:
                    lr = rate
                    break
            else:
                lr = schedule[-1][1]
        else:
            lr = lr_high if (decay_step is not None and i < decay_step) else lr_low

        backward_and_update(loss, lr)

        # track stats
        stepi.append(i)
        lossi.append(loss.item())
    return stepi, lossi


def plot_loss(stepi, lossi, filename="train_loss.png"):
    plt.figure()
    plt.plot(stepi, lossi)
    plt.xlabel("training step")
    plt.ylabel("loss")
    plt.savefig(plots_dir / filename, bbox_inches="tight")
    print(f"Saved loss plot to: {plots_dir / filename}")
    # plt.show()


# the learning rate search pushed the weights around (the last steps used lr = 1.0),
# so start again from fresh random weights
reset_parameters()

stepi, lossi = train(20000, decay_step=10000)


# --------------------------------------------------------------------------------------------------------------------
# 6. Evaluation on Train and Dev Splits
# --------------------------------------------------------------------------------------------------------------------


def split_loss(X, Y):
    with torch.no_grad():  # no gradients needed, we are only measuring
        return F.cross_entropy(forward(X), Y).item()


def report():
    tr = split_loss(Xtr, Ytr)
    dev = split_loss(Xdev, Ydev)
    print(f"train loss: {tr:.4f}")
    print(f"dev loss:   {dev:.4f}")
    print(f"gap (dev - train): {dev - tr:.4f}")


report()

"""
underfitting:
    if training loss and dev or test losses are roughly equal

it means our network is very small
to make improvements in performance, you will have to scale up in size
bump up the n_hidden to 300
which means now our number of neurons in the hidden layer is 300
"""


# --------------------------------------------------------------------------------------------------------------------
# 7. Scaling Up Hidden Layer (n_hidden=300, 30k Steps)
# --------------------------------------------------------------------------------------------------------------------

n_hidden = 300  # input_dim doesn't change, only the hidden layer gets bigger
reset_parameters()  # the weights have new shapes, so we need fresh ones

stepi, lossi = train(30000, decay_step=20000)
plot_loss(stepi, lossi)
report()

"""
you would notice that the error is not reducing that much
even though we have made the hidden layer much bigger
the bottleneck could be that the embeddings here are 2 dimensional
and we're cramming way too many characters into just two dimensions
and the neural net is not able to use that space effectively
"""


# --------------------------------------------------------------------------------------------------------------------
# 8. Visualizing 2D Character Embeddings
# --------------------------------------------------------------------------------------------------------------------

# every character is a dot at its 2 embedding numbers (column 0 is x, column 1 is y)
# after training, characters that behave alike (like the vowels) tend to sit close together
plt.figure(figsize=(8, 8))
plt.scatter(C[:, 0].data, C[:, 1].data, s=200)
for i in range(C.shape[0]):
    plt.text(
        C[i, 0].item(), C[i, 1].item(), itos[i], ha="center", va="center", color="white"
    )
plt.grid(which="minor")
plt.savefig(plots_dir / "embeddings.png", bbox_inches="tight")
print(f"Saved embeddings plot to: {plots_dir / 'embeddings.png'}")

# Required in a .py file to display the plot window
# plt.show()


# --------------------------------------------------------------------------------------------------------------------
# 9. Scaling Up Embeddings (emb_dim=15, n_hidden=300, 100k Steps)
# --------------------------------------------------------------------------------------------------------------------

emb_dim = 15
n_hidden = 300
input_dim = (
    block_size * emb_dim
)  # must be recomputed, now 5 * 15 = 75 numbers go into the hidden layer
reset_parameters()

# gentler 3-stage learning rate decay: 0.1 -> 0.03 -> 0.01 across 100k steps
stepi, lossi = train(
    100000,
    schedule=[(60000, 0.1), (85000, 0.03), (100000, 0.01)],
)
plot_loss(stepi, lossi, filename="train_loss_100k.png")
report()

"""
this is what you do,
you experiment with the hyperparameters (n_hidden, input_dim, emb_dim, etc. etc.)
and accordingly try to change stuff around and observe the plot
and focus on the error, try to reduce the error as much as you can
increase the number of iterations, try to increase/decrease the embedding dimensions and learning rate
how does the learning rate change over time and stuff
try to change the batch size
"""


# --------------------------------------------------------------------------------------------------------------------
# 10. Autoregressive Sampling: Generating New Names
# --------------------------------------------------------------------------------------------------------------------

g = torch.Generator().manual_seed(
    2147483647 + 10
)  # seeded, so we get the same names every run

with torch.no_grad():  # we are not training here, so no gradients needed
    for _ in range(20):  # 20 names
        out = []
        context = [0] * block_size  # initialize with all ... (start of a name)
        while True:
            # same steps as in training (embedding lookup -> hidden layer -> output layer),
            # for ONE context, so the input has shape (1, block_size)
            logits = forward(torch.tensor([context]))  # (1, vocab_size)
            probs = F.softmax(
                logits, dim=1
            )  # turns arbitrary numbers into a valid probability distribution
            # (softmax = exp, then divide by the row sum, the same two lines we wrote by hand in the bigram model)
            ix = int(
                torch.multinomial(probs, num_samples=1, generator=g).item()
            )  # sample the next character
            context = context[1:] + [
                ix
            ]  # slide the window, like when building the dataset
            out.append(ix)
            if ix == 0:  # sampled '.', the name is finished
                break

        print("".join(itos[i] for i in out))


# --------------------------------------------------------------------------------------------------------------------
# 11. Weight Initialization Deep Dive (What We Did & Why)
# --------------------------------------------------------------------------------------------------------------------
"""
WHAT WE DID:
1. In init_parameters():
   - W1 = torch.randn(...) * 0.2
   - b1 = torch.randn(...) * 0.01
   - W2 = torch.randn(...) * 0.01
   - b2 = torch.randn(...) * 0  (zero initialization)

WHY WE DID IT:
1. The Problem (Confidently Wrong at Step 0):
   - With standard normal initialization (randn, std=1.0), the logits (h @ W2 + b2)
     produce broad random numbers like -15 to +15.
   - Passing these extreme numbers through softmax (exp and normalize) causes the network
     to assign near 100% probability to some random wrong letter, and near 0% to the true letter.
   - The negative log-likelihood of a probability close to 0 is huge (-ln(10^-7) ≈ 16+),
     causing initial loss to blow up to ~20+ ("hockey stick" loss curve).
   - The model then wastes its first several thousand steps just squashing down those
     confidently wrong initial random weights instead of learning real language structure.

2. The Expected Baseline (Uniform Guessing):
   - Before seeing any training data, an honest model should have no preference among
     the 27 possible characters. Every character should have probability P = 1/27 ≈ 0.037.
   - The theoretical loss for uniform guessing is:
       loss = -ln(1/27) = ln(27) ≈ 3.2958 (~3.3)

3. Why Scaling W2 and b2 Fixes the Output:
   - By multiplying W2 by 0.01 and setting b2 to 0, logits = h @ W2 + b2 are all near 0.
   - e^0 = 1 for all characters, so softmax outputs equal probabilities (1/27) for every character.
   - As a result, the initial loss starts right around ~3.3 instead of ~20+.

4. Why Scaling W1 and b1 Fixes the Hidden Layer (Preventing Tanh Saturation):
   - tanh(x) flattens out (saturates) when |x| is large, producing gradients close to 0.
   - When pre-activations are too large, neurons get "stuck" and do not learn effectively.
   - Scaling W1 down by 0.2 keeps pre-activations in the linear region of tanh where
     gradients are healthy and active.
"""


# ------------------------------------------------------------------------------------------------------------------------
# CHRONOLOGICAL SUMMARY OF EXPERIMENTS & CHANGES (IN THE EXACT ORDER WE DID THEM)
# ------------------------------------------------------------------------------------------------------------------------
"""
STEP 1: UNCOMMENTING THE SAMPLING LOOP (LOOKING AT THE NAMES)
- What we did:
  Uncommented `print("".join(itos[i] for i in out))` inside the sampling loop at the end of the file.
- Why we did it:
  Loss numbers (like 1.97 or 2.05) only tell part of the story. To judge whether the language model is actually
  producing coherent English-sounding names, we need to inspect its generated samples directly.
- Outcome:
  The model generated names like: 'carmah.', 'amelia.', 'skarden.', 'kaleigh.', 'aliven.', 'abettel.'.
  These are noticeably more realistic and syllable-coherent than the bigram model (which produced fragments like 'cabr.').

STEP 2: ENHANCING THE TRAIN() FUNCTION FOR MULTI-STAGE SCHEDULES
- What we did:
  Extended `train()` with a `schedule` parameter:
      train(steps, schedule=[(cutoff1, lr1), (cutoff2, lr2), ...])
  while keeping backward compatibility with the original 2-stage `decay_step` mode.
- Why we did it:
  A sudden drop from lr=0.1 straight to lr=0.01 after step 30,000 is often too coarse. Adding an intermediate
  stage (e.g. 0.03) gives the optimizer a gentle transition to settle into sharper local minima without stalling.

STEP 3: TRAINING LONGER WITH A GENTLER DECAY (100,000 STEPS)
- What we did:
  In the final model configuration (emb_dim=10, n_hidden=200, block_size=5):
  Trained for 100,000 iterations using the 3-stage schedule:
    - Steps 0 to 60,000:   lr = 0.10 (fast initial descent)
    - Steps 60,000 to 85,000: lr = 0.03 (gentle intermediate refinement)
    - Steps 85,000 to 100,000: lr = 0.01 (fine-tuning at the minimum)
  Saved the loss curve to `makemore/makemore_vid2_mlp/train_loss_100k.png`.
- Why we did it:
  The loss curve showed that the model was still actively descending at 50,000 steps. Training longer with
  progressive decay squeezes out more performance before the loss plateaus.
- Outcome:
  - Train loss improved from 1.9732 -> 1.9236 (-0.05 reduction)
  - Dev loss improved from 2.0550 -> 2.0515 (-0.0035 reduction)

STEP 4: TRACKING THE GENERALIZATION GAP IN REPORT()
- What we did:
  Updated `report()` to compute and display:
      gap = dev_loss - train_loss
- Why we did it:
  As neural networks train longer and grow in capacity, they begin memorizing the training data instead of
  generalizing. Monitoring the gap (dev - train) is the diagnostic for overfitting:
    - Gap < 0.15: Healthy generalization.
    - Gap > 0.15: Overfitting is setting in; indicates we need regularization (weight decay, dropout)
      before scaling model capacity further.
  In our 100k run, gap was 0.1279, confirming the model remains in a healthy, non-overfit regime.

STEP 5: SCALING UP MODEL CAPACITY (EMB_DIM = 15, N_HIDDEN = 300)
- What we did:
  Scaled the network architecture:
    - emb_dim = 15 (up from 10)
    - n_hidden = 300 (up from 200)
    - input_dim = block_size * emb_dim = 5 * 15 = 75
- Why we did it:
  Testing Step 3 from the improvement roadmap: expanding embedding and hidden layer capacity to give the model
  more representational power to fit complex multi-character context patterns.
"""

# ------------------------------------------------------------------------------------------------------------------------------

"""

"""
