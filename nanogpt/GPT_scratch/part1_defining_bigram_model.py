from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

input_file = Path(__file__).resolve().parent / "input.txt"
with open(input_file, "r", encoding="utf-8") as f:
    text = f.read()

# print("length of dataset in characters: ", len(text))

# all unique characters that occur in the text
chars = sorted(set(text))
vocab_size = len(chars)
print("".join(chars))
print(vocab_size)





# ------------------------------------------------------------------
# 1. Tokenizing the input text
# ------------------------------------------------------------------

"""
tokenize means convert raw text as a string to some sequence of integers
since this is a character level model
we will translate individual characters into integers
"""

# create a mapping from characters to integers
stoi = {ch: i for i, ch in enumerate(chars)}  # maps {'a': 1, 'b': 2, .......}
itos = {
    i: ch for i, ch in enumerate(chars)
}  # maps stoi inversely {1: 'a', 2: 'b', ......}
encode = lambda s: [
    stoi[c] for c in s
]  # encoder: take a string, output a list of integers
decode = lambda l: "".join(
    [itos[i] for i in l]
)  # decoder: take a list of integers, output a string

# print(encode("hii there"))
# Output (based on placeholder chars): [2, 3, 3, 0, 5, 2, 1, 4, 1]

# print(decode(encode("hii there")))
# Output: hii there


# ------------------------------------------------------------------
# Encoder-decoder short note
# ------------------------------------------------------------------

# working of an encoder
'''
They aren't random numbers
they are fixed vocabulary IDs created earlier when you built your tokenizer
(stoi mapping) to convert characters into integers.

How 18, 47, etc. Were Assigned

Neural networks can only do math on numbers, not raw text strings.
Earlier in the script, the code scanned your entire text file, found every unique character,
sorted them alphabetically, and numbered them starting from 0:

# 1. Find all unique characters in the text and sort them
chars = sorted(list(set(text)))
# Result: ['\n', ' ', '!', '$', ..., 'A', 'B', 'C', ..., 'F', ..., 'a', 'b', ..., 'i', ...]

# 2. Assign each character its position in that sorted list

    stoi = { ch: i for i, ch in enumerate(chars) }

In that sorted list of 65 unique Shakespeare characters:
• Index 0 is '\n' (newline)
• Index 1 is ' ' (space)
• Index 15 is 'C'
• Index 18 is 'F'
• Index 47 is 'i'
• Index 56 is 'r'
• Index 57 is 's'
• Index 58 is 't'

How data Got Filled With Them

When you ran data = torch.tensor(encode(text)),
Python replaced every single character in the book with its assigned ID from stoi:

"First Ci"  ──▶  [stoi['F'], stoi['i'], stoi['r'], stoi['s'], stoi['t'], stoi[' '], stoi['C'], stoi['i']]
            ──▶  [18, 47, 56, 57, 58, 1, 15, 47]


So while ix contains random starting positions,
data[120:128] simply reads the already-encoded text sitting at those positions.
'''


# different types of tokenizers and how it would affect the working
"""
you can have very long sequence of integers with very small vocabularies (like the one we have),
or you can have short sequences of integers with very large vocabularies

depends on different types of encoding methods and tokenizers

Character-level tokenizer (what you have here):
    - Each single character is a token (`vocab_size` is tiny: around ~65 for Tiny Shakespeare, or 27 for lowercase names).
    - Because each token is just one character, the resulting integer sequence is very long,
        and the model has to figure out spelling/word structure from individual letters.

Subword / BPE tokenizers (e.g., Byte-Pair Encoding, like `tiktoken` / GPT tokenizers):
    - Common character sequences and frequent words/subwords become single tokens (for example, `"ing"`, `" the"`,
        or whole common words get one ID).
    - Vocabulary size is much larger (tens of thousands of tokens),
        while sequences become much shorter, letting the model attend over more text within the same `block_size`.

Word-level tokenizers:
    - Each word gets its own token ID.
    - Sequences are short, but vocabulary size explodes with rare words, typos, and inflections,
        and out-of-vocabulary words become tricky.
"""

# ------------------------------------------------------------------
# using the tokenizer on the entire names dataset
# ------------------------------------------------------------------

data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape, data.dtype) # output: torch.Size([1115394]) torch.int64
# print(data[:1000]) # output: below
"""
tensor([18, 47, 56, 57, 58,  1, 15, 47, 58, 47, 64, 43, 52, 39,  1, 44, 53, 56,
        43,  1, 43, 54, 43, 63, 47, 43, 54, 64, 47, 85,  1, 57, 52, 43, 58,  1,
        46, 43, 55, 43, 57,  1, 18, 47, 58, 57,  1, 43, 56, 58,  1, 58, 47, 58,
        ...
        (This will continue for exactly 1000 numbers)])
"""

# ------------------------------------------------------------------
# splitting the data into training and validation
# ------------------------------------------------------------------

n = int(0.9 * len(data))  # first 90% training data, rest validation
train_data = data[:n]
val_data = data[n:]


# ------------------------------------------------------------------------------------------------------
# pushing data into the transformer so it can train and learn those patterns
# -----------------------------------------------------------------------------------------------------

"""
we won't feed the entire text into the transformer all at once
that would be very computationally expensive
so when we train a transformer on a particular data set
we only work with chunks of the data set
and these chunks are a length and that maximum length is called block_size

"""

# explanation of get_batch
# ix = torch.randint(len(data) - block_size, (batch_size,))
"""
The standard syntax is torch.randint(low=0, high, size).
It returns a tensor filled with random integers uniformly sampled from the interval [low, high).

(batch_size,) is how many numbers you get.

low defaults to 0.
high is the first argument we pass.
size is a tuple defining the shape of the output tensor.

Say len(data) = 100, block_size = 8, and batch_size = 4:
torch.randint(92, (4,))   →   tensor([12, 55, 3, 91])


The high parameter: len(data) - block_size

This is the most crucial part. Why don't we just pick a number up to len(data)?

Imagine your data has 100 characters (len(data) = 100) and your block_size is 8.
If we picked a random starting index i of 98:
    Our input x slice would be data[98:106]. Error! We don't have 106 characters.
    Our target y slice would be data[99:107]. Error! Even further out of bounds.

To safely grab a sequence of length 8 for x, we must start at least 8 characters before the end.
To safely grab a sequence of length 8 for y (which is shifted by 1),
    we must start at least 9 characters before the end (8 for the block + 1 for the shift).

Therefore, the maximum valid starting index is len(data) - block_size - 1.
By using len(data) - block_size, we are being slightly conservative,
but it guarantees that our slice data[i : i + block_size + 1] for the targets will never throw an "Index out of bounds" error.

(Note: Because it's an exclusive upper bound in torch.randint, a starting index of 
len(data) - block_size
 is actually the absolute maximum we can safely pick, so this is perfectly exact).
"""

torch.manual_seed(1337)
batch_size = 4  # how many independent sequences will we process in parallel?
block_size = 8  # what is the maximum context length for predictions? (no of tokens in each chunk)


def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == "train" else val_data
    ix = torch.randint(
        len(data) - block_size, (batch_size,)
    )  # list of batch_size random start positions
    x = torch.stack([data[i : i + block_size] for i in ix])  # input window
    y = torch.stack(
        [data[i + 1 : i + block_size + 1] for i in ix]
    )  # same window shifted by 1
    return x, y


# how get_batch works
"""
To understand what `x` and `y` are in this specific block of code,
we have to look at the goal of the model: predicting the next character.

In this code, `x` and `y` are batches of sequences. 
*   `x` is the input context (what the model gets to see).
*   `y` is the target (what the model should predict).

Here is a concrete example to make it crystal clear.

### The Setup
Let's pretend our data is just a simple sentence: `"hello world"`.
Let's say we encode it to integers (using a simple `a=1, b=2...` mapping):
`data = [8, 5, 12, 12, 15, 0, 23, 15, 18, 12, 4]`

Let's set `block_size = 4` (context length) and `batch_size = 2` (number of parallel sequences).

### Step-by-Step Breakdown

1. `ix = torch.randint(len(data) - block_size, (batch_size,))`
    This picks random starting positions. Let's say it picks index `1` and index `7`.
        `ix = [1, 7]`

#------------------------------------------------------------------------------------------------------------
2. Creating `x` (The Inputs)

x = torch.stack([data[i:i+block_size] for i in ix])

*   For `i = 1`: `data[1 : 1+4]` -> `[5, 12, 12, 15]` (which spells `"ello"`)
*   For `i = 7`: `data[7 : 7+4]` -> `[15, 18, 12, 4]` (which spells `"orld"`)

So, `x` is a 2x4 tensor:

[[ 5, 12, 12, 15],
 [15, 18, 12,  4]]

#----------------------------------------------------------------------------------------------------------------------------
3. Creating `y` (The Targets)

y = torch.stack([data[i+1:i+block_size+1] for i in ix])

Notice the `i+1` and `block_size+1`. It grabs the exact same window, but shifted by exactly one character.
This is the whole trick behind language modeling. 
*   For `i = 1`: `data[2 : 2+4]` -> `[12, 12, 15, 0]` (which spells `"llo "`)
*   For `i = 7`: `data[8 : 8+4]` -> `[18, 12,  4, ?]` (let's pretend the next char is `!` = `99`) -> `[18, 12, 4, 99]`

So, `y` is a 2x4 tensor:

[[12, 12, 15,  0],
 [18, 12,  4, 99]]

---

### What the model sees during training

When the model processes the very first row, it looks at the inputs `x` and compares them to the targets `y`.
It learns these 4 rules simultaneously in one forward pass:

1.  Given input `5` (`e`), the next character should be `12` (`l`).
2.  Given input `5, 12` (`el`), the next character should be `12` (`l`).
3.  Given input `5, 12, 12` (`ell`), the next character should be `15` (`o`).
4.  Given input `5, 12, 12, 15` (`ello`), the next character should be `0` (` `).

### Summary
*   `x` is a matrix of size `(batch_size, block_size)` containing the context.
*   `y` is a matrix of size `(batch_size, block_size)` where every element is exactly
the character that follows the corresponding element in `x`. 

Because `y` is literally just `x` shifted right by one,
the code uses those different slice indices (`i:i+block_size` for `x`, and `i+1:i+block_size+1` for `y`)
to grab both from the raw text at the same time.
"""

xb, yb = get_batch("train")
# print('inputs:')
# print(xb.shape) # output: torch.Size([4, 8])
# print(xb)
# print('targets:')
# print(yb.shape)
print(yb)

# print('----')

for b in range(batch_size):  # batch dimension
    for t in range(block_size):  # time dimension
        context = xb[b, : t + 1]
        target = yb[b, t]
        # print(f"when input is {context.tolist()} the target: {target}")

'''
xb:
tensor([[24, 43, 58,  5, 57,  1, 46, 43],
        [44, 53, 56,  1, 58, 46, 39, 58],
        [52, 58,  1, 58, 46, 39, 58,  1],
        [25, 17, 27, 10,  0, 21,  1, 54]])

yb:
tensor([[43, 58,  5, 57,  1, 46, 43, 39],
        [53, 56,  1, 58, 46, 39, 58,  1],
        [58,  1, 58, 46, 39, 58,  1, 46],
        [17, 27, 10,  0, 21,  1, 54, 39]])
'''

# ------------------------------------------------------------------------------------------------------
# Implementing the bigram model
# -----------------------------------------------------------------------------------------------------


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    # idea behind idx
    """
    so what idx will do is
    every single integer in the input (xb)
    will refer to the embedding table defined in __init__
    and pluck out the row from the embedding table corresponding to its index

    eg:
    idx = 24
    will pluck out 24th row and so on

    so
    we'll pluck all the rows from xb
    and arrange them in the form (B,T,C)
    """

    # You give it input tokens (idx), and it gives back guesses (logits).
    # If you also give it the real next tokens (targets),
    # it checks how wrong the guesses were and gives you a mistake score (loss).

    # forward makes guesses (logits): It looks up each character in the table and gives scores for what might come next.
    def forward(self, idx, targets=None):
        # idx shape: 2D (B, T)

        # idx and targets are both (B, T) tensor of integers = (no of sequences in parallel, current sequence length)
        logits = self.token_embedding_table(
            idx
        )  # (B, T, C) = (batch_size, block_size, vocab_size)

        if targets is None:
            loss = None
        else:
            # look at the comments above
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets) # this measures the quality of logits wrt targets


        # why we will change the dimensions: what cross_entropy expects
        '''
        F.cross_entropy expects questions lined up as rows (N, C) and answers lined up as a 1D list (N,),
        rather than nested inside a 2D grid of sequences.
        The final loss it gives back is just one single number (the average error across all 32 questions).
        '''

   
        # what cross_entropy does
        '''
        # Reshapes logits (B, T, C) and targets (B, T) into (B*T, C) and (B*T,) so each token position is treated as a prediction.
            by using .view()
        # Applies softmax (exponentiating logits and dividing by their row sum) to convert raw scores into
            probabilities across all C characters.
        # Selects the predicted probability assigned to the true next token from targets.
        # Computes the negative log (-log(p)) of that target probability so low probabilities on the right token incur a high loss.
        # Averages those negative log-likelihood values across all B * T positions to produce the final scalar loss.
        '''

        return logits, loss

    # Starts a function that makes new text.
    # idx is the characters you already have,
    # and max_new_tokens is how many new characters you want to add.
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # get the predictions
            # feeds current characters (idx) into the model to get next-character guesses(logits)
            logits, loss = self(idx)

            # focus only on the last time step
            # has guesses for every character in the line so far.
            # -1 grabs only the guess for the very last character,
            # because that's the spot where the next character goes.
            logits = logits[:, -1, :] # becomes (B, C)
    
            # apply softmax to get probabilities
            # Turns those raw guess scores into clean percentages (probabilities) that add up to 100% (1.0)
            probs = F.softmax(logits, dim=-1) # (B, C)

            # sample from the distribution
            # Picks 1 next character randomly using those percentages
            # higher percentage means a better chance of getting picked, not a guarantee.
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)

            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)

        return idx

        # example of how the loop works
        '''
        Let's keep it super simple, bro. Pretend we only have 3 characters in our vocab (`C = 3`):
            so we'll predict one from 3 characters in each iteration

* `0` = `'a'`
* `1` = `'b'`
* `2` = `'c'`

We have 1 batch row (`B = 1`), starting with `'a'` (`idx = [[0]]`, shape `(1, 1)`), and we want `max_new_tokens = 2`.

---

### Loop 1: Generating Character #1

1. **`idx` starts as:** `[[0]]` (just `'a'`, shape `(1, 1)`).

2. **`logits, loss = self(idx)`**
Say the model gives scores for what comes after `'a'`:
`logits = [[[2.0, 0.5, -1.0]]]` (shape `(1, 1, 3)` — 1 row, 1 position, 3 char scores).

3. **`logits = logits[:, -1, :]`**
Grab the last position (`-1`), now shape `(1, 3)`:
`logits = [[2.0, 0.5, -1.0]]`

4. **`probs = F.softmax(logits, dim=-1)`**
Turn `[2.0, 0.5, -1.0]` into probabilities that sum to `1.0` (roughly):
`probs = [[0.78, 0.18, 0.04]]` (78% `'a'`, 18% `'b'`, 4% `'c'`).

5. **`idx_next = torch.multinomial(probs, num_samples=1)`**
Roll the weighted dice once—suppose it picks index `1` (`'b'`):
`idx_next = [[1]]` (shape `(1, 1)`).

6. **`idx = torch.cat((idx, idx_next), dim=1)`**
Glue `[[1]]` onto the right of `[[0]]`:
`idx = [[0, 1]]` (now `'ab'`, shape `(1, 2)`).

---

### Loop 2: Generating Character #2

1. **`idx` is now:** `[[0, 1]]` (`'ab'`, shape `(1, 2)`).

2. **`logits, loss = self(idx)`**
Model outputs guesses for *both* spots (`0` and `1`), shape `(1, 2, 3)`:
`logits = [[[-0.5, 1.0, 1.5], [0.2, 2.5, 0.1]]]`

3. **`logits = logits[:, -1, :]`**
We only care about the **last** spot (after `'b'`), shape `(1, 3)`:
`logits = [[0.2, 2.5, 0.1]]`

4. **`probs = F.softmax(logits, dim=-1)`**
Convert to probabilities (roughly):
`probs = [[0.08, 0.85, 0.07]]` (85% chance of `'b'`).

5. **`idx_next = torch.multinomial(probs, num_samples=1)`**
Suppose it picks index `1` (`'b'`) again:
`idx_next = [[1]]` (shape `(1, 1)`).

6. **`idx = torch.cat((idx, idx_next), dim=1)`**
Glue it onto the right:
`idx = [[0, 1, 1]]` (now `'abb'`, shape `(1, 3)`).

---

### Done!

`for _` finishes after 2 rounds and returns `[[0, 1, 1]]` — decode that and you get **`"abb"`**.
        '''


# Assuming vocab_size, xb, and yb are defined from previous cells
# For example:
# vocab_size = 65
# xb = torch.randint(0, vocab_size, (4, 8))
# yb = torch.randint(0, vocab_size, (4, 8))

m = BigramLanguageModel(vocab_size)
logits, loss = m(xb,yb)


# ------------------------------------------------------------------------------------------------------
# VERY IMPORTANT: FLOW OF IDX IN THE FUNCTION CALL 'DEF FORWARD'
# What exactly is happening and what is a position how it maps to the encoder and all
# tracing the get_batch function
# -----------------------------------------------------------------------------------------------------

# tracing get_batch line by line all the way up to idx
'''
Let's trace `get_batch` line by line and watch the shapes
change from a 1D list of numbers all the way to `xb` (which becomes `idx` in `forward`).

Suppose `len(train_data) = 1,000,000`, `batch_size = 4`, and `block_size = 8`.

### Step 1: Start with a 1D Tensor of All Tokens

`train_data` is one long 1D strip of token IDs:

* Shape: `(1000000,)` — 1 dimension, 1 million integers in a row.

#------------------------------------------------------------------------------------------------

### Step 2: Pick `batch_size` Random Start Positions

ix = torch.randint(len(data) - block_size, (batch_size,))

* Picks `4` random starting indices, say `tensor([120, 5040, 88, 991234])`.
* Shape: `(4,)` — a 1D tensor of `batch_size` start positions.

1. ix = torch.randint(len(data) - block_size, (batch_size,))
   - Generates a 1D tensor of shape (4,) containing random starting indices.
   - Subtracting `block_size` prevents slicing past the end of `data` (out-of-bounds).

---

#-------------------------------------------------------------------------------------------------

### Step 3: Slice One Chunk per Start Index (List of 1D Tensors)

- Each index `i` grabs a 1D tensor of shape (8,) containing the actual token IDs 
    (encoded characters) at positions `i` through `i+7`, not the index numbers themselves.
- Example: If `i=120` points to `"First Ci"`, `data[120:128]` -> tensor([18, 47, 56, 57, 58, 1, 15, 47]).

Inside the list comprehension:

    [data[i:i+block_size] for i in ix]


For each start index `i` in `ix`, `data[i : i + 8]` grabs `8` consecutive tokens from `train_data`:

* Item 0 (`i=120`): 1D tensor of shape `(8,)`
* Item 1 (`i=5040`): 1D tensor of shape `(8,)`
* Item 2 (`i=88`): 1D tensor of shape `(8,)`
* Item 3 (`i=991234`): 1D tensor of shape `(8,)`

So right before `torch.stack(...)`, you have a **Python list of 4 tensors**, where **each tensor has shape `(8,)**`.


#-----------------------------------------------------------------------------------------------------------------------------

120 is your starting position, and block_size (8) is the window length extending forward from it (120 through 127).

Visual Timeline Along data

text
Index in data:  ... 119 | 120  121  122  123  124  125  126  127 | 128 ...
                          ▲ ────────────────────────────────── ▲
                          │          block_size = 8            │
                    start index (i)                        end (120 + 8)
Use code with caution.
• Start (i): 120 (included)
• End (i + block_size): 128 (excluded in Python slicing, so it stops at 127)
• Total tokens grabbed for x: 8 consecutive tokens (120, 121, 122, 123, 124, 125, 126, 127)
(And for the answer key y, that exact same 8-token window simply shifts one step forward to cover 121 through 128.)

#--------------------------------------------------------------------------------------------------------------------------------

• 120 is a position in data (the entire book converted into numbers).
• 18 is the value stored at position 120 in data (which came from looking up 'F' in stoi).

The Two-Step Separation

1. stoi is just a small 65-item dictionary (The Alphabet)

stoi only has 65 entries (one for each unique character), so index 120 doesn't even exist in stoi. It simply maps characters to fixed IDs:
python
stoi = {'\n': 0, ' ': 1, ..., 'C': 15, ..., 'F': 18, ..., 'i': 47, ...}
Use code with caution.

2. data is the entire 1-million-character book (The Encoded Text)

data is a massive 1D tensor of length 1,000,000 where every letter of the book was replaced by its stoi ID:
# Original text at positions 120..127:
# Position:  120   121   122   123   124   125   126   127
# Letter:    'F'   'i'   'r'   's'   't'   ' '   'C'   'i'

# What `data` actually holds at those positions:
data[120] == 18   # Because stoi['F'] == 18
data[121] == 47   # Because stoi['i'] == 47
data[122] == 56   # Because stoi['r'] == 56

Summary of What Happens at i = 120

1. ix picks 120, which means: "Go to the 120th character of the book (data)."
2. data[120] reads the number sitting at that spot, which is 18 (representing 'F').
3. The next integer in the tensor (data[121]) is 47 (representing 'i').


# ------------------------------------------------------------------------------------------------------------------------

### Step 4: Stack Them into a 2D Tensor (`x`)

    x = torch.stack([data[i:i+block_size] for i in ix])

Stacks the Python list of four 1D (8,) tensors into a single 2D tensor of shape (4, 8).

`torch.stack(...)` takes those `4` tensors of shape `(8,)` and stacks them on top of each other as rows:


- Shape of `x`: `(4, 8)` — i.e., `(batch_size, block_size)` (2D: `4` rows, `8` columns).


`y` follows the exact same shape path, just shifted by `+1`:

    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

- Shape of `y`: `(4, 8)` — i.e., `(batch_size, block_size)`.

# -------------------------------------------------------------------------------------------------------------------------

### Step 5: `xb` Gets `x`, and `forward` Receives `xb` as `idx`

xb, yb = get_batch('train')   # xb has shape (4, 8)
logits, loss = m(xb, yb)      # inside forward(self, idx, targets), idx IS xb -> shape (4, 8)

So the shape flow from start to `idx` is:
`train_data` `(N,)` -> `ix` `(B,)` -> 4 slices of `(T,)` -> `xb` `(B, T)` -> `idx` `(B, T)`.


# --------------------------------------------------------------------------------------------------------------------------

The output of `[data[i:i+block_size] for i in ix]` is a Python `list` of `4` separate 1D tensors,
where each tensor has length `8` (shape `(8,)`):

[
    tensor([ ... 8 token IDs starting at index 120 ... ]),
    tensor([ ... 8 token IDs starting at index 5040 ... ]),
    tensor([ ... 8 token IDs starting at index 88 ... ]),
    tensor([ ... 8 token IDs starting at index 991234 ... ]),
]


### Key Details About This Output

* **Type:** A standard Python `list` (`type(...) == list`), **not** a single tensor yet.
* **Length of list:** `4` (`batch_size`), one item per start index in `ix`.
* **Shape of each element inside the list:** `(8,)` (`block_size`), a 1D tensor of `int64` token IDs.

Because it is a list of separate 1D tensors rather than one 2D grid, the next line (`torch.stack(...)`) combines those `4` tensors of shape `(8,)` into a single 2D tensor `x` of shape **`(4, 8)`**.

#----------------------------------------------------------------------------------------------------------------------

'''


# is prediction happening right now?
'''

There is no prediction at all right now. This step is strictly data preparation (creating the answer key),
before the model has even seen the text or made a single guess.

Why 47 is the Ground Truth (The Answer Key)

Right now, you are inside the get_batch() function.
Its only job is to cut out flashcard questions (x) and their exact right answers (y) directly from your original book (data):
• data[120] (18 / 'F') goes into x → This is the question you will show the model.
• data[121] (47 / 'i') goes into y → This is the correct answer from the actual book (not a guess!).


When the Actual Prediction Happens

The prediction happens later in your training loop, once you pass x into the model:
# 1. Data Prep (What you are looking at right now — NO predictions yet)
    xb, yb = get_batch('train') 

# 2. Prediction & Grading (Happens next in the training loop)
    logits, loss = model(xb, yb)

1. model(xb) looks at 18 ('F') and makes its own guess
    (which at the start of training will be a terrible/wrong prediction, like guessing 'z' instead of 'i').

2. loss compares the model's wrong guess against yb (47 / 'i')
    the true next character you sliced out earlier
    to calculate how wrong the model was and update its weights.

'''


# ------------------------------------------------------------------------------------------------------
# training the model
# -----------------------------------------------------------------------------------------------------

