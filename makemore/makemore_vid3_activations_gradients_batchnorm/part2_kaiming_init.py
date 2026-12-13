"""
PART 2: Choosing the Initial Weight Scale (Kaiming Init and Gain)
Video: TODO(user): timestamp link
Reading order: part1 -> part2 -> part3 -> part4 -> part5
Builds on: part1_tanh_saturation.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

plots_dir = Path(__file__).resolve().parent  # plots are saved next to this file

# --------------------------------------------------------------------------------------------------
# how do you know what to multiply the initial W1 with?
# --------------------------------------------------------------------------------------------------

"""
how do you know what to multiply the initial W1 with, how do you calculate that?
assume you have a very large and complex neural network, you can't tune every layer by hand

where does 0.2 come from? we picked it by hand
there is a principled way (Kaiming init): weights = randn * gain / sqrt(fan_in)
for tanh the gain is 5/3, and fan_in = 30 here, so the std of the weights would be (5/3) / sqrt(30) = about 0.30
(only the weights get this, b1 just stays small)
"""

# kaiming init
"""
KAIMING INIT:

Kaiming initialization (also called He initialization)
sets starting weights for neural network layers so signal variance stays stable
across deep layers when using ReLU and similar activations
"""

"""
terms:
    gaussian (normal distribution): the bell curve, most numbers are near the middle. torch.randn samples from it
    mean: the average. zero mean means the numbers are centered around 0
    standard deviation (std): how spread out the numbers are (the typical distance from the mean)
        randn has std 1, randn * 0.2 has std 0.2, randn * 5 has std 5
    unit standard deviation: std = 1
    fan_in: how many inputs go into ONE neuron (in our W1 that is the number of rows: 10 x 3 = 30)
    non-linearity: the squashing function after the matrix multiplication (tanh, relu)
    gain: how much we boost the weights to make up for the squashing of the non-linearity

we want the numbers at every layer to stay a gaussian with about the same std
if the std shrinks layer after layer, the signal and gradients vanish
if it grows, tanh saturates (the problem we just fixed)
and in a deep network the mistake adds up layer after layer, so the scale has to be about right
"""

"""
tanh, just like ReLU, is a contractive transformation
that means you take the output distribution from the matrix multiplication
and then you squash it in some way
(the output of tanh is narrower than its input: a unit gaussian goes in, std of about 0.63 comes out)

so to fight the squeezing in, we need to boost the weights a little bit
so that we renormalize everything back to unit standard deviation
that boost is the gain
"""

"""
if there is no non-linearity (just matrix multiplications) the gain is 1
otherwise the gain depends on the non-linearity, pytorch has the recommended values:
torch.nn.init.calculate_gain(nonlinearity)
    linear / conv / sigmoid: 1   (nothing squashes the distribution, so no boost is needed)
    tanh: 5/3
    relu: sqrt(2)   (relu throws away half of the distribution, so it needs a bigger boost)
    leaky relu: sqrt(2 / (1 + slope**2))
    selu: 3/4

torch.nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="tanh") does the whole formula for you
    (careful: it expects w with shape (out, in), but our W1 is (in, out), so we do it by hand below)
mode="fan_in" keeps the activations stable in the forward pass
mode="fan_out" keeps the gradients stable in the backward pass

Karpathy says this matters less today than it used to, because of residual connections,
normalization layers (like batch norm) and better optimizers (like Adam)
"""

# --------------------------------------------------------------------------------------------------
# the network parameters (with the hand-picked scales for now)
# --------------------------------------------------------------------------------------------------

n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 200  # the number of neurons in the hidden layer of the MLP
vocab_size = 27  # number of characters: 26 letters + '.'
block_size = 3  # context length: how many characters we take to predict the next one

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
C = torch.randn(vocab_size, n_embd, generator=g)
W1 = (
    torch.randn(n_embd * block_size, n_hidden, generator=g) * 0.2
)  # 0.2 is the hand-picked scale
b1 = torch.randn(n_hidden, generator=g) * 0.01
W2 = (
    torch.randn(n_hidden, vocab_size, generator=g) * 0.01
)  # tiny on purpose, so the starting logits are about 0
b2 = torch.randn(vocab_size, generator=g) * 0

parameters = [C, W1, b1, W2, b2]
print(sum(p.nelement() for p in parameters))  # number of parameters in total (11897)
for p in parameters:
    p.requires_grad = True

# --------------------------------------------------------------------------------------------------
# what happens to a gaussian when it goes through a matrix multiplication?
# --------------------------------------------------------------------------------------------------

x = torch.randn(1000, 10)  # 1000 examples with 10 inputs each, a unit gaussian
w = torch.randn(10, 200) / 10**0.5  # 10 is the fan_in, so we divide by sqrt(fan_in)
y = x @ w
print(x.mean(), x.std())  # mean about 0, std about 1
print(
    y.mean(), y.std()
)  # mean about 0, std still about 1, thanks to the division by sqrt(fan_in)
# (without the division, y.std() would be about sqrt(10) = 3.16: the gaussian gets much wider)

plt.figure(figsize=(20, 5))
plt.subplot(121)
plt.hist(x.view(-1).tolist(), 50, density=True)
plt.title("x (input)")
plt.subplot(122)
plt.hist(y.view(-1).tolist(), 50, density=True)
plt.title("y = x @ w (output): same width as x")

plt.savefig(plots_dir / "gaussian_through_matmul.png", bbox_inches="tight")
print(f"Saved plot to: {plots_dir / 'gaussian_through_matmul.png'}")
# plt.show()  # use this instead if you run in a GUI environment (it does nothing with the Agg backend)
plt.close()

# --------------------------------------------------------------------------------------------------
# Example of how to reduce the W1 weights and calculate what number to multiply W1 with
# --------------------------------------------------------------------------------------------------

# (in a .py file you need print() to see these values)
print(
    torch.randn(10000).std()
)  # about 1, this is the spread of a gaussian with zero mean and unit standard deviation
print(
    (torch.randn(10000) * 0.2).std()
)  # about 0.2, multiplying scales the gaussian down (a narrower bell curve)

gain = 5 / 3  # suggested gain for a tanh function
fan_in = (
    n_embd * block_size
)  # inputs going into one hidden neuron: 10 embedding numbers x 3 characters = 30
stand_dev = gain / fan_in**0.5  # this will give about 0.30 (0.304)
print("std for W1:", stand_dev)

# --------------------------------------------------------------------------------------------------
# now use it
# --------------------------------------------------------------------------------------------------

# multiply the W1 weights with this number (only W1, b1 stays small: * 0.01)
W1 = torch.randn(fan_in, n_hidden, generator=g) * stand_dev
parameters = [C, W1, b1, W2, b2]  # rebuild the list, it still pointed to the old W1
for p in parameters:
    p.requires_grad = True
print("W1 std:", W1.std().item())  # about 0.30
