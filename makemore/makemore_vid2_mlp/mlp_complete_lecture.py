"""
REFERENCE: multi-layer perceptron complete lecture (single-file version)
Video: TODO(user): timestamp link
Reading order: mlp_data.py -> part1_mlp_building_net.py -> part2_mlp_train.py
TODO(user): confirm whether this is the original single-file version that mlp_data.py, part1 and part2 were split from
Not imported by any other file.
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt  # for making figures
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------------------------
# 1. Load Dataset & Build Character Vocabulary (stoi / itos)
# --------------------------------------------------------------------------------------------------------------------

# read in all the words
names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()

# print(words[:8])
# print(len(words))

# build the vocabulary of characters and mappings to/from integers
chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}  # {a: 1, b: 2, c: 3,.....}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # {1: a, 2: b, 3: c,.....}
# print(itos)

# --------------------------------------------------------------------------------------------------------------------
# 2. Sliding Window Dataset Builder (Small 5-Name Slice)
# --------------------------------------------------------------------------------------------------------------------

# build the dataset
block_size = (
    3  # context length: how many characters do we take to predict the next one?
)
# we're taking 3 characters to predict the fourth one

X, Y = (
    [],
    [],
)  # X is input to the neural net and y is the labels for each example inside X
# generalized: set num_words = len(words) to use the full dataset instead of hardcoding [:5]
num_words = len(words)
for w in words[:5]:
    # print(w)  # emma, emma gives 5 examples alone
    context = [0] * block_size
    # print(context)
    for ch in w + ".":
        ix = stoi[ch]  # ix is the integer for the character we're about to predict
        X.append(context)  # stores the current running context
        # print("X", X)
        Y.append(ix)
        # print("Y", Y)
        # print("".join(itos[i] for i in context), "--->", itos[ix])

        # sliding window, drops the oldest character and adds the new one
        # window moves one step forward every time
        context = context[1:] + [ix]

X = torch.tensor(X)
Y = torch.tensor(Y)


# --------------------------------------------------------------------------------------------------------------------
# 3. Lookup Table & Hidden Layer Forward Pass
# --------------------------------------------------------------------------------------------------------------------

"""
now we'll build the neural net that takes X as input and predicts Y

# C is a lookup table with one row per character and 2 numbers per row
# those two numbers are the character's "embedding"
# initially the numbers are random but they get adjusted with training

Why do this instead of one-hot?
    One-hot gave each character 27 numbers, mostly zeros.
    An embedding squeezes each character into just 2 useful numbers.
    With 3 characters of context, the network input is then 3 x 2 = 6 numbers instead of 3 x 27 = 81.

1. Creating embeddings:
    Our 27 letters will have 2-dimensional embeddings

    X has no embedding dimension, since it holds only integers.
"""

"""
print(C[5]) # this will give the embeddings on position 5
print(X[13,2]) # It is example at index 13 (the 14th, because counting starts at 0) and context position 2 (the 3rd of the 3 characters)
print(C[X]) # This looks up the embedding for every character in every context at once. Each integer in X is replaced by its 2 numbers, so the shape goes from (32, 3) to (32, 3, 2): 32 examples, 3 characters each, 2 numbers per character.
print(C[X][13,2]) # embedding of example 13, context position 2 (2 numbers)
print(C[1]) # this gives the same output as C[X][13,2] because X[13, 2] is 1
"""


# generalized: derive vocab_size from itos/stoi instead of hardcoding 27, and use emb_dim instead of hardcoding 2
vocab_size = len(itos)
emb_dim = 2  # embedding dimensions
C = torch.randn(
    (vocab_size, emb_dim), requires_grad=True
)  # embedding table: vocab_size characters, each represented by emb_dim numbers

emb = C[X]
# print("emb shape", emb.shape)
# print("C[X]", C[X])

# ------------------------------------------------------------------------------------------------------------------

"""
constructing the hidden layer

# emb.shape = [32, 3, 2]
#   32 = number of training examples (rows of X), made from the first 5 names
#    3 = block_size, the context length (3 characters per example)
#    2 = embedding size (the 2 columns of C, 2 numbers per character)

usually we do:
    emb @ W1 + b1
but emb.shape = [32,3,2]

# we want [32, 6] because:
#   W1 has 6 rows (3 characters x 2 numbers each), so every example must be ONE row of 6 numbers.
#   (32, 3, 2) @ (6, 100) fails, because the last dimension (2) doesn't match W1's first dimension (6).
#   Each hidden neuron should also see all 3 characters' embeddings together, side by side.
"""

"""

# turning [32,3,2] into [32,6]

torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], 1 )
torch.cat(torch.unbind(emb, 1), 1).shape
    # this is way more inefficient

print(emb.shape)
emb.view(32,6) # tells pytorch to view the original shape of [32,3,2] by [32,6]

# a = torch.arange(18) # creates an array of elements from 0 to 17
# a.storage() # one dimensional vector view of the numbers, this is how the tensor is represented in the computer memory


input_dim:
    # Each example in X has block_size (3) characters (like '.', 'e', 'm').
    # Each character gets emb_dim (2) numbers from C (say [0.4, -0.1]).
    # Put all 3 characters' numbers side by side for one example: 2 + 2 + 2 = 6 numbers total!
    # or block_size * emb_dim

Why W1 needs input_dim rows (W1 = torch.randn((input_dim, n_hidden))):
    # Every hidden neuron needs one weight per incoming number for a single example.
    # If each flattened example has 6 numbers (input_dim = 6),
        then W1 must have 6 rows so the matrix multiplication (@) lines up cleanly.

Why emb.view(X.shape[0], input_dim) uses it:
    # Before .view(...), emb has shape (batch_size, block_size, emb_dim)—for example (32, 3, 2).
    # .view(X.shape[0], input_dim) squashes the last two dimensions (3 and 2) into one flat list of 6 numbers per example,
        giving shape (32, 6).

what if I do:
    h = torch.tanh(emb.view(-1, input_dim) @ W1 + b1) 
        Putting -1 as the first dimension in emb.view(-1, input_dim) tells PyTorch:
            "Figure out the number of rows automatically for me, while making sure each row has input_dim numbers."
"""


# generalized: compute input_dim from block_size * emb_dim (or emb.shape[1] * emb.shape[2]) and use n_hidden instead of hardcoding 100
n_hidden = 100  # neurons in the hidden layer
input_dim = (
    block_size * emb_dim
)  # how many numbers go into the hidden layer for a single training example
W1 = torch.randn((input_dim, n_hidden), requires_grad=True)
b1 = torch.randn(
    n_hidden, requires_grad=True
)  # n_hidden neurons (a number we choose), so one bias per neuron

# generalized: use X.shape[0] (or -1) for batch size and input_dim instead of hardcoding (32, 6)
h = torch.tanh(
    emb.view(-1, input_dim) @ W1 + b1
)  # applying activation function as well
# print(h)

# ------------------------------------------------------------------------------------------------------------------------

"""
so this concept of log likelihood is for understanding purposes only
in reality we use cross entropy
cuz in every step of log likelihood, we create a new tensor with new values, which is very inefficient


in cross entropy, pytorch clusters all the operations

we cannot pass very large numbers through the logits
eg:
logits = torch.tensor([-100, -3, 0, 100])
counts = logits.exp()
exp(100) will overflow to inf (and inf / inf then gives nan, "not a number")

what pytorch does in cross entropy is that it calculates the highest number in logits
and subtracts that number with the complete array so it equalises

so:
logits = torch.tensor([-100, -3, 0, 100]) - 100
greater number becomes zero and all other numbers become some negative number

"""

"""
the final layer

You exponentiate logits (logits.exp()) because:
    # raw outputs from a linear layer (h @ W2 + b2) can be negative, zero,
        or huge positive numbers—and probabilities cannot be negative and must add up to 1 (100%) across each row.
    # Taking e^x (exp()) turns any real number into a strictly positive number,
        # and then dividing by the row sum turns those positive "fake counts" into clean probabilities.

"""

"""
loss = -prob[torch.arange(32),Y].log().mean():
    # prob: A table of predicted probabilities with shape (32, 27)
        (32 examples, and 27 character probabilities in each row).
    # torch.arange(32): Creates the row numbers 0, 1, 2, ..., 31—one for each example in the batch.
    # Y: Holds the true next-character number for each of the 32 examples (for example, 5 for 'e', 13 for 'm', etc.).
    # prob[torch.arange(32), Y]:
        # Pairs each row with its true answer column and grabs just those 32 probabilities!
        # Example: Row 0 picks column Y[0], Row 1 picks column Y[1], ..., Row 31 picks column Y[31].
        # You get back a 1D list/tensor of 32 numbers—the model's predicted probability for the right character on each example.
    # .log(): Takes the natural logarithm (ln) of each of those 32 probabilities.
        # Since probabilities are between 0 and 1, .log() produces negative numbers (or 0 if probability is 1.0)
        # A high probability like 0.8 gives ~ -0.22 (small negative),
        # while a tiny probability like 0.01 gives ~ -4.61 (big negative).
    # - (minus sign out front):
        # Flips the negative numbers into positive loss numbers so that higher loss = worse predictions
        # and lower loss = better predictions (which is what training wants to push down)
    # .mean():
        # Averages all 32 loss values into one single number (loss),
        # giving you a single score to judge how well the batch is doing.
"""


"""
F.cross_entropy(logits,Y):

# What it does:
    # Combines logits.exp(), row normalization (prob), taking .log(), picking the right Y columns, and taking .mean()
    # all inside one built-in PyTorch function.

# Why it's better:
    # It avoids creating extra temporary tensors at every step and shifts logits by subtracting the row max first
    # so exp(100) doesn't blow up into inf or nan.
"""

# --------------------------------------------------------------------------------------------------------------------
# 4. Output Layer, Logits & Cross-Entropy Loss
# --------------------------------------------------------------------------------------------------------------------

# connects the hidden layer (n_hidden neurons) to each character in the vocabulary (vocab_size)
W2 = torch.randn((n_hidden, vocab_size), requires_grad=True)
b2 = torch.randn(vocab_size, requires_grad=True)

logits = h @ W2 + b2

loss = F.cross_entropy(logits, Y)
parameters = [C, W1, b1, W2, b2]

# exponentiate the logits first
# counts = logits.exp()

# converting into probabilities (normalize into probabilities)
# prob = counts / counts.sum(1, keepdim=True) # sum along the row

"""
For each training example, it looks up the probability the model gave to the actual right next letter,
takes the negative log of that probability (so bad guesses give a high loss and good guesses give a low loss),
and then averages those numbers across all examples into one single score (loss)
"""
# negative log likelihood loss
# loss = -prob[torch.arange(32),Y].log().mean()


# --------------------------------------------------------------------------------------------------------------------
# 5. Backward Pass & Learning Rate Search Loop
# --------------------------------------------------------------------------------------------------------------------

# set the gradients to zero
for p in parameters:
    p.grad = None

loss.backward()

lr = 0.1

# update weights
with torch.no_grad():
    for p in parameters:
        assert p.grad is not None
        p -= lr * p.grad


"""
right now we're operating on too big of a data
to reduce the load, what we will do is create random mini batches of data to operate on
"""

"""
ix = torch.randint(0, X.shape[0], (32,)):
    # Instead of passing all 228,146 rows of names.txt at once every step (which is slow),
        torch.randint(0, X.shape[0], (32,)) picks 32 random row indices (X[ix] and Y[ix]) for one quick step.
    # Faster updates, slightly noisier loss—totally normal!
"""


# -------------------------------------------------------COMBINED--------------------------------------------------------

for p in parameters:
    p.requires_grad = True

lre = torch.linspace(-3, 0, 1000)  # makes 1000 evenly spaced numbers from -3 to 0
lrs = (
    10**lre
)  # uses those numbres as exponents of 10, giving learning rates from 10^-3 up to 10^0
lri = []
lossi = []

for i in range(1000):
    # minibatch construct

    ix = torch.randint(0, X.shape[0], (32,))

    # forward pass
    emb = C[X[ix]]  # (32,3,2)
    h = torch.tanh(
        emb.view(-1, input_dim) @ W1 + b1
    )  # (32,100) # (batch_size,n_hidden)
    logits = h @ W2 + b2  # (32, 27)
    loss = F.cross_entropy(logits, Y[ix])
    # print(loss.item())

    # backward pass
    for p in parameters:
        p.grad = None

    loss.backward()

    # update
    lr = lrs[i]
    with torch.no_grad():
        for p in parameters:
            assert p.grad is not None
            p -= lr * p.grad

    # track stats
    lri.append(lre[i])
    lossi.append(loss.item())
print(loss.item())

plt.plot(lri, lossi)


# -------------------------------------------------------------------------------------------------------------------------

"""
Conceptual notes from the lesson:
    Pick a learning rate from the plot (plt.plot(lri, lossi)):
        Too small: loss barely moves.
        Too big: loss bounces wildly or shoots up (nan).
        Sweet spot: right before it starts blowing up (often around 0.1 in this model).

Train, then decay learning rate:
    # Train for a bunch of steps at the chosen learning rate, then lower it by 10x (for example 0.1 → 0.01)
        near the end to fine-tune more gently.

Train / Dev (Validation) / Test split (80% / 10% / 10%):
    Train (80%):
        Used to actually update C, W1, b1, W2, b2.
    Dev / Validation (10%):
        Used to tune settings ("hyperparameters" like n_hidden, emb_dim, block_size, or learning rate)
        without peeking at the test set.
    Test (10%):
        Kept untouched until the end to check how well the model handles brand-new names it never trained or tuned on.
        (If a huge model gets low loss on train but high loss on test,
        it overfit—memorized examples instead of learning patterns.)
"""


"""
# after observing the graph, we can figure out a good learning rate
# then accordingly choose the learning rate which will be best
# we ran a range of learning rates through the dataset and figured which one would be the best
# we log the exponent

# first you find a decent learning rate with the approach above
# then you start with that learning rate and you train for a while
# and then at the end you do a learning rate decay:
    # decay the learning rate by a factor of 10 and you do a few more steps
    # and then you get a trained network


# data split:
# training split, dev/validation split, test split
# 80% train (update parameters), 10% dev/validation (tune hyperparameters), 10% test (final evaluation)
"""


# --------------------------------------------------------------------------------------------------------------------------

"""
we're now building the dataset by distributing it into parts
training split, dev split, test split
"""


# --------------------------------------------------------------------------------------------------------------------
# 6. Full Dataset Splits (Train 80%, Dev 10%, Test 10%) & Evaluation
# --------------------------------------------------------------------------------------------------------------------

# build the dataset
def build_dataset(words):
    block_size = (
        3  # context length: how many characters do we take to predict the next one?
    )
    X, Y = [], []
    for w in words:
        # print(w)
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            # print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix]  # crop and append

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y


random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))  # index cutoffs for 80% (n1) of the shuffled word list
n2 = int(0.9 * len(words))  # index cutoffs for 90% (n2) of the shuffled word list

Xtr, Ytr = build_dataset(
    words[:n1]
)  # First 80% of words → training set (tr). Used to actually update C, W1, b1, W2, b2
Xdev, Ydev = build_dataset(
    words[n1:n2]
)  # Middle 10% of words (from n1 up to n2) → dev / validation set (dev). Used to test ideas and pick good settings (like n_hidden, emb_dim, or learning rate).
Xte, Yte = build_dataset(
    words[n2:]
)  # Last 10% of words (from n2 to the end) → test set (te). Kept aside for checking final performance on unseen words.


"""
Concrete Example (With 100 Words)

Suppose len(words) = 100:
    n1 = int(0.8 * 100) → 80
    n2 = int(0.9 * 100) → 90

Now look at what each slice grabs:
    words[:n1] (words[:80]): Items 0 through 79 → 80 words (80%) for training.
    words[n1:n2] (words[80:90]): Items 80 through 89 → 10 words (10%) for dev / validation.
    words[n2:] (words[90:]): Items 90 through 99 → 10 words (10%) for testing
"""

emb = C[Xtr]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ytr)
print(loss.item())

emb = C[Xdev]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Ydev)
print(loss.item())

"""
underfitting:
    if training loss and dev or test losses are roughly equal

it means out network is very small
to make improvements in performance, you will have to scale up in size
bump up the n_hidden to 300
"""
