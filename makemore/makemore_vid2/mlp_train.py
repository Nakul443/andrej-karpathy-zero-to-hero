from pathlib import Path

import matplotlib.pyplot as plt  # for making figures
import torch
import torch.nn.functional as F
from mlp_data import Xdev, Xtr, Ydev, Ytr, block_size, itos, vocab_size

# Directory where generated plots will be saved
plots_dir = Path(__file__).resolve().parent

# Trains the same network that mlp_walkthrough.py builds step by step, but on the full training split,
# using mini-batches. The network is packaged into small functions so nothing is written twice:
#   init_parameters()      creates the weights (C, W1, b1, W2, b2)
#   reset_parameters()     creates fresh weights and points the names C, W1, b1, W2, b2 at them
#   forward(Xb)            runs a batch of contexts through the network and returns the logits
#   backward_and_update()  one gradient descent step
#   train()                many gradient descent steps on random mini-batches (defined in the training section)

torch.manual_seed(42) # same random mini-batches on every run

# ------------------------------------------------------------------------------------------------------------------------
# the network
# ------------------------------------------------------------------------------------------------------------------------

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
    W1 = torch.randn((input_dim, n_hidden), generator=g)
    b1 = torch.randn(n_hidden, generator=g)  # one bias per hidden neuron
    W2 = torch.randn(
        (n_hidden, vocab_size), generator=g
    )  # connects the hidden layer to each character in the vocabulary
    b2 = torch.randn(vocab_size, generator=g)
    parameters = [C, W1, b1, W2, b2]
    for p in parameters:
        p.requires_grad = True
    return parameters


def reset_parameters():
    # uses the CURRENT emb_dim / n_hidden / input_dim, so change those first if you want a different size
    global parameters, C, W1, b1, W2, b2
    parameters = init_parameters()
    C, W1, b1, W2, b2 = parameters


def forward(Xb):
    # Xb: (batch_size, block_size) integers
    emb = C[Xb]  # (32, 3, 2)  (batch_size, block_size, emb_dim)
    h = torch.tanh(
        emb.view(-1, input_dim) @ W1 + b1
    )  # (32, 100)  (batch_size, n_hidden), tanh is the activation function
    # -1 means "work out the number of rows for me", so this works for any batch size
    logits = h @ W2 + b2  # (32, 27)  (batch_size, vocab_size)
    return logits


def backward_and_update(loss, lr):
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


# ------------------------------------------------------------------------------------------------------------------------
# mini-batches
# ------------------------------------------------------------------------------------------------------------------------

"""
right now we're operating on too big of a data
to reduce the load, what we will do is create random mini batches of data to operate on
"""

"""
ix = torch.randint(0, Xtr.shape[0], (32,)):
    # Instead of passing all the rows of the training set at once every step (about 182,000 rows, which is slow),
        torch.randint(0, Xtr.shape[0], (32,)) picks 32 random row indices (Xtr[ix] and Ytr[ix]) for one quick step.
    # Faster updates, slightly noisier loss—totally normal!
"""

batch_size = 128
# number of training examples fed into the neural network
# to compute the loss and update the weights in a single step

# ------------------------------------------------------------------------------------------------------------------------
# finding a good learning rate
# ------------------------------------------------------------------------------------------------------------------------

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
# print(loss.item())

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
plt.show()


# ------------------------------------------------------------------------------------------------------------------------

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
# training (added: this follows your notes above, the lr search only finds the learning rate)
# ------------------------------------------------------------------------------------------------------------------------


def train(steps, decay_step, lr_high=0.1, lr_low=0.01):
    # gradient descent on random mini-batches
    # using a fixed learning rate with decay: lr_high until decay_step, then lr_low (10x smaller)
    # returns the step numbers and the loss at every step, so we can plot how the loss changes
    stepi = []  # the step number (0, 1, 2, ...), the x-axis of the loss plot
    lossi = []  # the loss at each step
    for i in range(steps):
        # minibatch construct
        ix = torch.randint(0, Xtr.shape[0], (batch_size,))

        # forward pass
        logits = forward(Xtr[ix])  # (32, 27)
        loss = F.cross_entropy(logits, Ytr[ix])

        # backward pass + update
        lr = lr_high if i < decay_step else lr_low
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
    plt.show()


# the learning rate search pushed the weights around (the last steps used lr = 1.0),
# so start again from fresh random weights
reset_parameters()

stepi, lossi = train(20000, decay_step=10000)


# ------------------------------------------------------------------------------------------------------------------------
# evaluation: loss on the whole training split and on the dev split
# ------------------------------------------------------------------------------------------------------------------------


def split_loss(X, Y):
    with torch.no_grad():  # no gradients needed, we are only measuring
        return F.cross_entropy(forward(X), Y).item()


def report():
    print("train loss:", split_loss(Xtr, Ytr))
    print("dev loss:", split_loss(Xdev, Ydev))


report()

"""
underfitting:
    if training loss and dev or test losses are roughly equal

it means our network is very small
to make improvements in performance, you will have to scale up in size
bump up the n_hidden to 300
which means now our number of neurons in the hidden layer is 300
"""


# ------------------------------------------------------------------------------------------------------------------------
# bumping up the neural net
# ------------------------------------------------------------------------------------------------------------------------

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


# ------------------------------------------------------------------------------------------------------------------------
# visualizing all the characters on X and Y coordinates
# ------------------------------------------------------------------------------------------------------------------------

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
plt.show()


# ------------------------------------------------------------------------------------------------------------------------
# now we'll be bumping up the embeddings dimensions from 2 to 10
# and reduce the neurons in the hidden layer to 200
# and train for 50,000 iterations
# ------------------------------------------------------------------------------------------------------------------------

emb_dim = 10
n_hidden = 200
input_dim = (
    block_size * emb_dim
)  # must be recomputed, now 3 * 10 = 30 numbers go into the hidden layer
reset_parameters()

stepi, lossi = train(50000, decay_step=30000)
plot_loss(stepi, lossi)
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


# ------------------------------------------------------------------------------------------------------------------------
# sampling from the model
# ------------------------------------------------------------------------------------------------------------------------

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

        # print("".join(itos[i] for i in out))
