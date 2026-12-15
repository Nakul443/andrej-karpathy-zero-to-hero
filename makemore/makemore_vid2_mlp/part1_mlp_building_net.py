"""
PART 1: building the neural network step by step
Video: TODO(user): timestamp link
Reading order: mlp_data.py -> part1_mlp_building_net.py -> part2_mlp_train.py
Builds on: mlp_data.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

import torch
import torch.nn.functional as F
from mlp_data import build_dataset, vocab_size, words

block_size = 3  # lecture setting (mlp_data.py uses 5 for the full training runs)

# This file builds the neural net step by step on a SMALL dataset, so the shapes are easy to follow.
# (the dataset is built in mlp_data.py, the full training loop is in part2_mlp_train.py)
#
# The picture we are following (Bengio et al. 2003):
# (the picture is reference_mlp_network.png in this folder)
#   indexes of the 3 previous characters -> table look-up in C -> hidden layer (tanh) -> softmax -> next character

# small dataset: the first 5 names (emma, olivia, ava, isabella, sophia) give 32 examples
# (emma gives 5 examples alone)
X, Y = build_dataset(words[:5], block_size)


# --------------------------------------------------------------------------------------------------------------------
# 1. Character Embeddings Lookup Table (C)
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
print(X[13,2]) # It is example at index 13 (the 14th, because counting starts at 0) and context position 2 (the 3rd of the 3 characters). Here it is 1 ('a')
print(C[X]) # This looks up the embedding for every character in every context at once. Each integer in X is replaced by its 2 numbers, so the shape goes from (32, 3) to (32, 3, 2): 32 examples, 3 characters each, 2 numbers per character.
print(C[X][13,2]) # embedding of example 13, context position 2 (2 numbers)
print(C[1]) # this gives the same output as C[X][13,2] because X[13, 2] is 1
"""


# generalized: vocab_size comes from mlp_data.py (derived from itos/stoi) instead of hardcoding 27, and use emb_dim instead of hardcoding 2
emb_dim = 2  # embedding dimensions
C = torch.randn(
    (vocab_size, emb_dim), requires_grad=True
)  # embedding table: vocab_size characters, each represented by emb_dim numbers

emb = C[X]
# print("emb shape", emb.shape)
# print("C[X]", C[X])


# --------------------------------------------------------------------------------------------------------------------
# 2. Hidden Layer Construction: Context Flattening (.view) & Tanh Activation
# --------------------------------------------------------------------------------------------------------------------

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
    # this is way more inefficient (it creates a new tensor)

print(emb.shape)
emb.view(32,6) # tells pytorch to view the original shape of [32,3,2] as [32,6]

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


# --------------------------------------------------------------------------------------------------------------------
# 3. Output Layer & Cross-Entropy Loss (F.cross_entropy vs Manual NLL)
# --------------------------------------------------------------------------------------------------------------------

"""
so this concept of log likelihood is for understanding purposes only
in reality we use cross entropy
cuz in every step of log likelihood, we create a new tensor with new values, which is very inefficient


in cross entropy, pytorch clusters (fuses) all the operations together

we cannot pass very large numbers through the logits
eg:
logits = torch.tensor([-100, -3, 0, 100])
counts = logits.exp()
exp(100) is so big that it overflows to inf (and inf / inf then gives nan, "not a number")

what pytorch does in cross entropy is that it calculates the highest number in logits
and subtracts that number from the complete array so it equalises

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
# 4. Final Forward Pass & Loss Calculation
# --------------------------------------------------------------------------------------------------------------------

# connects the hidden layer (n_hidden neurons) to each character in the vocabulary (vocab_size)
W2 = torch.randn((n_hidden, vocab_size), requires_grad=True)
b2 = torch.randn(vocab_size, requires_grad=True)

logits = h @ W2 + b2  # (32, 27)

loss = F.cross_entropy(logits, Y)
parameters = [C, W1, b1, W2, b2]
# print("loss on the small dataset:", loss.item())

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


# --------------------------------------------------BACKWARD PASS----------------------------------------------------------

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

# one step on 32 examples is a tiny improvement.
# next: part2_mlp_train.py repeats this thousands of times, on random mini-batches of the full training set.
