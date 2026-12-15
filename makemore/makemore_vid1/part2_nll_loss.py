"""
PART 2: Negative log likelihood loss
Video: TODO(user): timestamp link
Builds on: part1_bigram_counts_and_sampling.py
New in this part: TODO
Deliberately NOT done (and why): TODO
Setup code (names, stoi/itos, N) is repeated from part 1 on purpose, so this file runs on its own.
"""

# we will calculate the loss

from pathlib import Path

import torch

# --------------------------------------------------------------------------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------------------------------------------------------------------------

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()

# --------------------------------------------------------------------------------------------------------------------
# 2. Build Vocabulary & Character Mappings (stoi and itos)
# --------------------------------------------------------------------------------------------------------------------

# 26 lowercase English letters + special '.' character for start/end token
chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}  # maps {'a': 1, 'b': 2, .......}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # maps stoi inversely {1: 'a', 2: 'b', ......}

# --------------------------------------------------------------------------------------------------------------------
# 3. Create & Populate 27x27 Bigram Count Matrix (N)
# --------------------------------------------------------------------------------------------------------------------

N = torch.zeros((27, 27), dtype=torch.int32)

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1

# --------------------------------------------------------------------------------------------------------------------
# 4. Normalized Probability Matrix (P) & Model Smoothing
# --------------------------------------------------------------------------------------------------------------------

# Model smoothing: (N + 1) adds 1 pseudo-count to every bigram so no probability is ever 0 (preventing log(0) = -inf)
"""
model smoothing:
    involves adding some fake counts to everything
    eg: P = (N+1).float()
    this way you can avoid cases where P[ix1][ix2] = 0 which in turn leads to inf when we do log(0)

    the more we add, the more uniform the model will be
    the less you add, the more peaked model will be
"""
P = (N + 1).float()
P /= P.sum(1, keepdim=True)

# --------------------------------------------------------------------------------------------------------------------
# 5. Mathematical Concept: Likelihood, Log-Likelihood, Negative Log-Likelihood (NLL)
# --------------------------------------------------------------------------------------------------------------------

"""
So far the model can generate names, but we can't say whether it is good.
"The names look bad" is a feeling, not a number.
We need a single number that says how well the model's probabilities match the real data,
so we can compare models and later train one to improve it.

The idea: if the model is good, it should give high probability to the bigrams that actually appear in real names.

# Goal: one number that says how good the model is.
# A good model gives HIGH probability to the bigrams that really occur in the data.

# GOAL: maximize likelihood of the data w.r.t. model parameters (statistical modeling)
# the probabilities given in the table are the model parameters
# equivalent to maximizing the log likelihood (because log is monotonic)
# equivalent to minimizing the negative log likelihood
# equivalent to minimizing the average negative log likelihood

# log(a*b*c) = log(a) + log(b) + log(c)
"""

# concept of log_likelihood and why we need it
"""
Likelihood = product of all the bigram probabilities the model assigns to the data.
    Higher is better.

We use log-likelihood instead:
    log(a * b) = log(a) + log(b), so the product becomes a sum.
    This avoids tiny numbers, and higher is still better.
    log(1) = 0 (perfect), and log of smaller probabilities is more negative.

We use the NEGATIVE log-likelihood (NLL) as the loss:
    a loss should be minimized, so we flip the sign.
    The lowest possible NLL is 0, and higher means worse predictions.

Training = finding the parameters that minimize the NLL.
"""


# summary of log_likelihood thingy and why we need nll
"""
Log likelihood is a negative number, and the closer it is to 0, the better the model.
Putting a minus sign in front just turns it positive.
-38  →  38
It's the same information written differently. After the flip, a smaller number means a better model, and 0 is perfect.
So "-38 vs -20" becomes "38 vs 20", and 20 wins either way.
We only flip it because training is built to make a number smaller, so we hand it a number where smaller = better.
That kind of number is called a loss.

# Likelihood = product of all bigram probabilities the model gives to the real data (higher = better fit).
# Log turns that product into a sum: log(a*b) = log(a) + log(b). Log probs are <= 0, and closer to 0 is better.
# Negative flips the sign (-38 -> 38): same information, but now "smaller = better", like a loss.
# Average (divide by number of bigrams) makes the loss comparable no matter how big the dataset is.
# Training = adjust the model to make this average NLL as small as possible (0 would be perfect).
"""


# why average
"""
Why average
The raw NLL is a sum, so it grows with the number of bigrams.

Example: two models, same quality.
Model tested on 3 names (16 bigrams): NLL = 38
Same model tested on 30,000 names (about 230,000 bigrams): NLL = 550,000
Same model, wildly different numbers, only because there's more data. You can't compare them.

Dividing by the number of bigrams gives the average loss per bigram:
38 / 16        = 2.4
550,000 / 230,000 = 2.4
Now both say the same thing: "on average, the model's mistake per bigram is about 2.4."
That number is comparable across datasets of any size.
"""


# --------------------------------------------------------------------------------------------------------------------
# 6. Evaluating Loss on Real Names (First 3 Names & Average NLL)
# --------------------------------------------------------------------------------------------------------------------

# you can actually calculate the probability for any word
# "andrej"
# "peter"
# for w in ["peter"] and try to run the loop and understand the result

log_likelihood = 0.0
n = 0

for w in words[:3]:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        prob = P[ix1, ix2]
        # how likely does the model think that ix2 follows ix1
        # Looks up the entry at row ix1 (given current character ch1) and column ix2 (next character ch2)
        # in the normalized probability matrix P.
        # That value is P(ch2 | ch1) the probability that ch2 follows ch1.

        logprob = torch.log(prob)
        log_likelihood += logprob
        n += 1
        print(
            f"{ch1}{ch2}: {prob:.4f} {logprob:.4f}"
        )  # Prints the two-character bigram followed by its probability formatted to 4 decimal places


print(f"{log_likelihood=}")
nll = -log_likelihood
print(f"{nll=}")
print(f"{nll / n}")  # n = number of bigrams counted


# --------------------------------------------------------------------------------------------------------------------
# 7. Looking Ahead to Neural Networks
# --------------------------------------------------------------------------------------------------------------------

"""
IMPORTANT NOTE: THE NUMBERS MENTIONED ABOVE IN THE P MATRIX WILL NOT BE STORED
THEY'RE CALCULATED BY A NEURAL NETWORK

AND WE WILL CHANGE THESE PARAMETERS TO MAXIMIMZE THE LIKELIHOOD
"""
