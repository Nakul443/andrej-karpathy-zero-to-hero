"""
PART 1: Bigram counts and sampling
Video: TODO(user): timestamp link
Builds on: nothing (starts here)
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

from pathlib import Path

# import matplotlib.pyplot as plt
import torch

# --------------------------------------------------------------------------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------------------------------------------------------------------------

# e.g., if the script is /project/src/scripts/train.py, .parent is /project/src/scripts

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()
# A str method that splits the big string into a list of substrings on line boundaries (\n, \r, \r\n, etc.)
# and discards the line-break characters themselves

# print(words[:10])


# --------------------------------------------------------------------------------------------------------------------
# 2. Bigram Counting with Python Dictionary
# --------------------------------------------------------------------------------------------------------------------

"""
take the name 'isabella'
    what we will do now is write bigram language model
    we are given one character and we will try to predict the next character in the sequence
    # so we basically have to understand which characters are likely to follow other characters
    # and the simplest way would be to do it by counting
    # so we will count the bigrams pair how often any of these combinations occurs in the training set
"""

"""
    w[1:]: String slicing from index 1 to the end of w.
        This produces a substring containing w minus its first character.

    Edge case:
        If w is a single-character string (e.g., "a") or an empty string (""),
            w[1:] is "" (empty string),
        so zip(w, w[1:]) yields zero pairs
        and the inner loop runs 0 times without error.

    zip(w, w[1:]):
        Built-in function that takes two iterables (w and w[1:])
        and yields tuples (a, b) pairing elements at matching positions until the shorter iterable is exhausted.

    For w = "emma":
    w has characters at indices 0, 1, 2, 3: 'e', 'm', 'm', 'a'
    w[1:] has characters starting from index 1: 'm', 'm', 'a'

    zip("emma", "mma") yields:
        ('e', 'm'), ('m', 'm'), ('m', 'a').
        Because "mma" has length 3,
        zip() stops after 3 pairs—no 'a' at the end.

    ch1, ch2:
        Tuple unpacking on each iteration of the inner loop,
        assigning the first character of the pair
        to ch1 and the second character to ch2.
        """
# explanation of the loop is given in the comments above

b = {}
for w in words:
    chs = (
        ["<S>"] + list(w) + ["<E>"]
    )  # '<S>' and '<E>' mark the start and end of a name (replaced by '.' further down)
    for ch1, ch2 in zip(chs, chs[1:]):
        bigram = (ch1, ch2)
        b[bigram] = b.get(bigram, 0) + 1
        # Looks up bigram in dictionary b.
        # If bigram is already a key in b, it returns its current integer count;
        # if not yet present,
        # it safely returns the default value 0 instead of raising a KeyError.
        # print(ch1, ch2)


# .items() returns (key, value) pairs,
# so each element in the sorted() call is a tuple (bigram, count)
# key=lambda kv: -kv[1] sorts by count (kv[1]);
# the '-' makes it descending (largest first)

# for (ch1, ch2), count in sorted(b.items(), key=lambda kv: -kv[1]):
#     print(f"({ch1}, {ch2}): {count}")


# --------------------------------------------------------------------------------------------------------------------
# 3. 2D Tensor (N) & Vocabulary Mapping (stoi / itos)
# --------------------------------------------------------------------------------------------------------------------

"""
it's much easier to keep all this counting information
    in a 2D array instead of a dictionary
so we're going to store this information in a 2d array
and the rows are going to be the first character of the bigram
    and the columns are going to be the second character
and each entry in this 2-D array will tell us
    how often the second character follows the first character in the data set

we will be using tensors, which make it very easy to manipulate individual entries
"""


# so we have 26 characters of the alphabet + 1 extra '.'
# we removed the <S> and <E>
# One shared token . works for both jobs:
# . followed by a letter means "name starts with this letter",
# and a letter followed by . means "name ends here".
chars = sorted(list(set("".join(words))))  # set removes duplicates
stoi = {s: i + 1 for i, s in enumerate(chars)}  # maps {'a': 1, 'b': 2, .......}
# print(chars)
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # maps stoi inversely {1: 'a', 2: 'b', ......}

N = torch.zeros((len(stoi), len(stoi)), dtype=torch.int32)
# N[1,3] += 1
# print(N)


"""
# enumerate(chars) yields pairs of (index, element)
    # as it iterates over chars
    # for example, (0, 'a'), (1, 'b'), (2, 'c').
    # {s: i for i, s in ...} creates a dict where:
        # Key (s) = the character/element from chars
        # Value (i) = its 1-based index (1, 2, ...)
# print(stoi)
"""


for w in words:
    chs = ["."] + list(w) + ["."]  # '.' marks the start and end of a name
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]  # convert each token to its integer index with stoi dictionary
        ix2 = stoi[ch2]

        N[ix1, ix2] += (
            1  # goes to the ix1 row and the ix2 column of the 27x27 tensor and increments the count
        )


# -------------------------------------------------------------------------------------------------------------------

"""
when you do print(N[3,3])
    you get tensor(42, dtype=torch.int32)

so if you need to see .... do .item()

Indexing a tensor returns a 0-dimensional tensor, which prints as tensor(149, dtype=torch.int32).
.item() extracts the plain Python number (149).
"""

# print(N[3,3].item()) # this shows the actual value inside it


# --------------------------------------------------------------------------------------------------------------------
# 4. Converting Counts to Probabilities (Matrix P)
# --------------------------------------------------------------------------------------------------------------------

# (Note: Plotting code was moved to makemore/makemore_vid1/bigram_plot.py to avoid redrawing on every run)

"""
we now want to compute probabilities from the 'N' tensor and then sample from them
we're creating a probability distribution
this gives us the probability of any single character being the first character of a name

why are we calculating the probabilities:
    Because the counts alone can't be used to generate names.
    Probabilities are what turn the table into a model that can make predictions.

**Counts are just a summary of the data.**
    `N[1, 3] = 550` would mean "ac" appeared 550 times,
    but that number depends on how big your dataset is. With twice as many names,
    every count doubles, yet the underlying pattern hasn't changed.

What you actually want to know is:
    *given that I'm at 'a', how likely is it that 'c' comes next?* That's a ratio, not a raw count.

**Normalizing turns each row into a distribution.**
    Dividing a row by its sum gives numbers between 0 and 1 that add up to 1.
    Row `i` then answers: "given the current character is `i`, what's the chance of each possible next character?"
    That is exactly what a bigram language model is: a way to predict the next character from the current one.

**Sampling needs them.**
    To "sample" means to randomly pick an outcome,
    where more likely outcomes (higher probability) get picked more often, like rolling a weighted die.
    `torch.multinomial` picks an index at random, weighted by the probabilities you give it.
    If `.`→`a` has probability 0.14 and `.`→`q` has probability 0.0001,
    then 'a' is chosen far more often than 'q' as a first letter, just like in real names.
    That's how the generated names end up looking name-like instead of random letter soup.

**The process, step by step:**
    1. Start at `.` (row 0) and sample a first letter from that row's probabilities.
    2. Use that letter's row to sample the next letter.
    3. Keep going until you sample `.`, which means the name is finished.

**Later, probabilities let you measure quality.**
    Once you have `P[i, j]`, you can compute how likely the model thinks a real name is (the likelihood, and then the loss).
    This is how you tell whether one model is better than another, and it's the foundation for training neural networks later on.

**In short:**
    counting learns the pattern, normalizing turns that pattern into predictions,
    and sampling uses the predictions to generate new names.

"""


"""
p = N[0].float():
    # N[0] is row 0, which is all the bigrams starting with '.',
    # i.e. how often each letter starts a name.
    # .float() converts from int32 to float32, because you need decimals for probabilities.

p = p / p.sum():
    # divide each count by total so all values add up to 1
    # p[k] will be the probability that a name start with a character 'k'

g = torch.Generator().manual_seed(2147483647):
    Creates a random number generator with a fixed seed, so results are reproducible every run.

p = torch.rand(3, generator=g)
    Generates 3 random numbers between 0 and 1 using that generator.

torch.multinomial(p, num_samples=20, replacement=True, generator=g):
    draws 20 random index samples from a discrete probability distribution defined by tensor p,
    using a specific PyTorch random number generator g and sampling with replacement.
    After picking an index, it stays in the pool for subsequent draws—
    so the same index can appear multiple times in the 20 samples
    (essential when generating sequences or sampling more times than len(p))
    With replacement=False, each index can be drawn at most once.
"""

p = N[0].float()
# print(N[0])
# print(p)
p = p / p.sum()
# print(p)  # this will print all the probabilities in row 0
# # tensor([0.0000, 0.1377, 0.0408, 0.0481, 0.0528, ...])
# # these are all the normalized probabilities, they all sum up to 1
# # p[1] = 0.1377 means about 13.8% of names start with "a". This is the most common first letter.

"""
example of 3 random numbers to show how multinomial works

g = torch.Generator().manual_seed(2147483647)
p = torch.rand(3, generator=g)
p = p / p.sum()
print(p)
# Three random numbers normalized to sum to 1
# It has no connection to names. Karpathy uses it because 3 numbers are easy to look at while he explains torch.multinomial
# The seed 2147483647 makes it reproducible,
    # so you will see these same values if you run it with the same seed on a fresh generator.


print(torch.multinomial(p, num_samples=20, replacement=True, generator=g))
    # This draws 20 samples of an index (0, 1, or 2), where the chance of picking each index follows p = [0.6064, 0.3033, 0.0903].
    # expected proportions: about 60% of samples will be 0, 30% will be 1, 9% will be 2
    # with only 20 samples the actual counts will deviate from this
    # draws from 3 indexes 0,1,2 only cuz of p = torch.rand(3, generator=g)

"""

# Normalize the full 27x27 count matrix row-wise into probabilities
P = N.float()  # float copy of the counts; we'll normalize it into probabilities next
# see keepdim_explained.md (or makemore/keepdim.txt if it was not moved) for why keepdim=True matters here
P /= P.sum(1, keepdim=True)  # every row inside 'P' now sums to 1

"""
P.sum(0, keepdim=True) # adds up each column (collapses the rows), giving a [1, 27] tensor of column totals
print(P.sum(0, keepdim=True).shape) # output: torch.Size([1,27]), 0 means add down each column (collapse the rows).
print(P.sum(1, keepdim=True).shape) # output: torch.Size([27,1]), 1 means add across each row (collapse the columns).
"""


# --------------------------------------------------------------------------------------------------------------------
# 5. Autoregressive Sampling: Generating New Names
# --------------------------------------------------------------------------------------------------------------------

"""
It generates 50 names.
Each name is built one character at a time:
    look up the row for the current character,
    turn it into probabilities,
    sample the next character,
    and repeat until you sample . (the end marker).
"""

g = torch.Generator().manual_seed(2147483647)
#  # ix is a standard python int, it'll make lookups easy and clean
# ix = int(torch.multinomial(p, num_samples=1, replacement=True, generator=g).item())
# print(itos[ix])

for i in range(50):
    ix = 0
    out = []
    while True:
        p = P[ix]  # slicesout row ix from P (a 1D tensor of length 27)
        # grabs 27 probabilities for what comes after the current character ix
        # inside this loop will print a 27-element tensor on every single character of all 50 names
        # (one probability for each possible next character, given that the current character index is ix).

        # print("p", p)
        # p = N[ix].float()  # row ix from bigram count matrix 'N'
        # p = (
        #     p / p.sum()
        # )  # normalizes the counts into a valid probability distribution summing to 1.0
        # # p = torch.ones(27) / 27.0
        ix = int(
            torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        )
        out.append(itos[ix])
        # print("out", out)
        if ix == 0:
            break
    print("".join(out))

# the results of this loop will be horrible cuz the bigram model is horrible
# so we'll hard code p so that the p / p.sum() makes everything equally likely
# you will notice that bigram model is somewhat better as compared to the equally likely result

# the names from this loop look bad because a bigram model only sees one previous character.
# to compare, uncomment p = torch.ones(27) / 27.0 in the loop: every character becomes equally likely (pure random letters).
# the bigram output is still noticeably more name-like than that uniform baseline.

# -------------------------------------------------------------------------------------------------------------------
