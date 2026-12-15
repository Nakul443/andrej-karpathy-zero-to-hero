"""
SHARED MODULE: shared data module (imported by part1 and part2, not a lesson on its own)
Video: TODO(user): timestamp link
Reading order: mlp_data.py -> part1_mlp_building_net.py -> part2_mlp_train.py
Builds on: None
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

import random
from pathlib import Path

import torch

# Dataset for the MLP (multi-layer perceptron) character model: 3 previous characters -> predict the next one.
#
# The other two files import from here:
#   part1_mlp_building_net.py  builds the network step by step on a small batch, to understand the shapes
#   part2_mlp_train.py        trains it on the training split and checks the loss on the dev split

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

# generalized: derive vocab_size from itos/stoi instead of hardcoding 27
vocab_size = len(itos)

# --------------------------------------------------------------------------------------------------------------------
# 2. Sliding Window Dataset Construction (build_dataset)
# --------------------------------------------------------------------------------------------------------------------

# build the dataset
block_size = (
    5  # context length: how many characters do we take to predict the next one?
)
# we're taking block_size characters to predict the next one (the lecture uses 3, block_size = 5 here)


def build_dataset(words, block_size=block_size):
    # X is input to the neural net and Y is the labels for each example inside X
    # the model only ever sees X (the context). Y is the right answer, used afterwards to compute the loss.
    X, Y = [], []
    for w in words:
        # print(w)  # emma, emma gives 5 examples alone
        context = [0] * block_size  # start of a name: block_size '.' characters
        for ch in w + ".":
            ix = stoi[ch]  # ix is the integer for the character we're about to predict
            X.append(context)  # stores the current running context
            Y.append(ix)
            # print("".join(itos[i] for i in context), "--->", itos[ix])

            # sliding window, drops the oldest character and adds the new one
            # window moves one step forward every time
            # (this creates a NEW list each time, so the lists already stored in X are not changed)
            context = context[1:] + [ix]  # crop and append

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    # print(X.shape, Y.shape)
    return X, Y


# --------------------------------------------------------------------------------------------------------------------
# 3. Dataset Splits: Train (80%), Dev / Validation (10%), Test (10%)
# --------------------------------------------------------------------------------------------------------------------

"""
we're now building the dataset by dividing it into parts:
training split, dev split, test split

Train / Dev (Validation) / Test split (80% / 10% / 10%):
    Train (80%):
        Used to actually update C, W1, b1, W2, b2.
    Dev / Validation (10%):
        Used to tune settings ("hyperparameters" like n_hidden, emb_dim, block_size, or learning rate)
        without peeking at the test set.
    Test (10%):
        Kept untouched until the end to check how well the model handles brand-new names it never trained or tuned on.
        (If a huge model gets low loss on train but high loss on test,
        it overfit, it memorized examples instead of learning patterns.)
"""

# shuffle a COPY of the names, so `words` itself stays in file order (emma, olivia, ava, ...)
# that way part1_mlp_building_net.py can use the first few names for its small example
shuffled_words = words.copy()
random.seed(42)
random.shuffle(shuffled_words)
n1 = int(
    0.8 * len(shuffled_words)
)  # index cutoffs for 80% (n1) of the shuffled word list
n2 = int(
    0.9 * len(shuffled_words)
)  # index cutoffs for 90% (n2) of the shuffled word list

Xtr, Ytr = build_dataset(
    shuffled_words[:n1]
)  # First 80% of words → training set (tr). Used to actually update C, W1, b1, W2, b2
Xdev, Ydev = build_dataset(
    shuffled_words[n1:n2]
)  # Middle 10% of words (from n1 up to n2) → dev / validation set (dev). Used to test ideas and pick good settings (like n_hidden, emb_dim, or learning rate).
Xte, Yte = build_dataset(
    shuffled_words[n2:]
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
