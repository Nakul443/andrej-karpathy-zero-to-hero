# consider the following example:

import torch
from torch import nn
from torch.nn import functional as F

# few notes about self-attention
"""
1. Attention as a communication mechanism:
Think of it like nodes in a directed graph.
Each node "looks at" and gathers information from other nodes.
The information is aggregated using a weighted sum, where the weights depend on the data itself.

2. No spatial notion:
Attention itself has no concept of space or distance.
It just operates over a set of vectors.
Because of this, positional encoding must be added to tokens so the model knows where they are in a sequence.

3. Independence across the batch dimension:
Every example in a batch is processed completely independently. They never "talk" to each other.

4. Encoder vs. Decoder attention blocks:

    Encoder: Just deletes the line that applies triangular masking (tril),
        allowing all tokens to communicate with each other.
    Decoder: Uses triangular masking,
        so it is usually used in autoregressive settings (like language modeling, where you generate one token at a time).

5. Self-attention vs. Cross-attention:
    Self-attention: Keys and values are produced from the same source as the queries.
    Cross-attention: Queries come from one source (labeled x in the notes),
        while keys and values come from some other, external source (e.g., an encoder module).
"""

torch.manual_seed(1337)

# --------------------------------------------------------------------------------------------------------------------
# 1. Toy Context Setup: Batch (B), Time (T), Channels (C)
# --------------------------------------------------------------------------------------------------------------------

B, T, C = (
    4,
    8,
    2,
)  # batch, time (how many tokens at once, block_size), channels (vocab_size)
x = torch.randn(B, T, C)
print(x.shape)

# open the comments: flow should be from previous context to the next context
"""
token in the 5th location should not talk to the tokens in the 6th, 7th and the 8th position
because they are the future tokens in the sequence

The token on the 5th location should only talk to the
4th, 3rd, 2nd, 1st

this way information only flows from previous context to current timestamp
and we cannot get any information from the future because we are about to try to predict the future

"""

# easiest way for the tokens to communicate with each other
"""
do average of all the preceding elements

eg:
we're at the fifth token
we will take the channels (vocab_size) from this step and all other steps and average them all
"""

# --------------------------------------------------------------------------------------------------------------------
# 2. Version 1: Nested For-Loops (Averaging Past Tokens)
# --------------------------------------------------------------------------------------------------------------------

# explanation for xprev[b,] comma
"""
That comma is just how PyTorch lets you slice **multiple dimensions at once** instead of writing `x[b][:t+1]`.

Since `x` has shape **`(4, 8, 2)`** (`B=4` sequences, `T=8` positions, `C=2` channels),
`x[b, :t+1]` gives instructions for the **first two dimensions**
and leaves the **third dimension (`C=2`) untouched** (which in Python means "keep all `2` channels").

----------------------------------------------------------------------------------------------------------------------

### What the Comma Means: `x[b, :t+1]`

Think of `x[ ... ]` as answering questions one dimension at a time, separated by commas:

1. **Before the comma (`b`):** *"Which sequence (batch row) am I looking at?"* (`0`, `1`, `2`, or `3`).
    Picking a single integer `b` collapses that first dimension.

2. **After the comma (`:t+1`):** *"Which positions (time steps) in that sequence do I want?"*
    From the start (`0`) up to `t` (inclusive).

3. **Nothing after `:t+1`:** *"What about the `2` channel numbers at each position?"
    * Keep **all `2` of them** for every position we just picked.

So `x[b, :t+1]` is just a clean shorthand for `x[b][:t+1][:]`.

----------------------------------------------------------------------------------------------------------------------

### What `xprev` Actually Looks Like (With Numbers)

Let's pick **sequence `b = 0**` (the first of the 4 sequences) and suppose its
`8` positions (`t = 0` through `7`) have `2` numbers (`C = 2`) each, like this:

Sequence b = 0 (8 positions, 2 channels each):
  t = 0:  [ 0.18, -0.47 ]
  t = 1:  [ 0.32,  0.11 ]
  t = 2:  [-0.85,  1.24 ]
  t = 3:  [ 0.60, -0.15 ]
  t = 4:  [-0.22,  0.90 ]
  t = 5:  [ 1.05,  0.40 ]
  t = 6:  [-0.50, -0.30 ]
  t = 7:  [ 0.77,  0.12 ]

Now watch what `xprev = x[0, :t+1]` looks like as `t` moves forward:

* **At `t = 0**` (`x[0, :1]` -> indices `0`):
`xprev` has shape **`(1, 2)`** (1 position, 2 channels):
[[ 0.18, -0.47 ]]


* **At `t = 1**` (`x[0, :2]` -> indices `0, 1`):
`xprev` has shape **`(2, 2)`** (2 positions, 2 channels):
[[ 0.18, -0.47 ],
 [ 0.32,  0.11 ]]


* **At `t = 4**` (the 5th position, `x[0, :5]` -> indices `0, 1, 2, 3, 4`):
`xprev` has shape **`(5, 2)`** (5 positions, 2 channels):

[[ 0.18, -0.47 ],   # t = 0
 [ 0.32,  0.11 ],   # t = 1
 [-0.85,  1.24 ],   # t = 2
 [ 0.60, -0.15 ],   # t = 3
 [-0.22,  0.90 ]]   # t = 4



Notice how `xprev` **grows taller** one row at a time as `t` goes from `0` to `7`, while always keeping `2` columns (`C = 2`).

---------------------------------------------------------------------------------------------------------------------------------

### How `torch.mean(xprev, 0)` Uses That Shape

When `xprev` is a 2D box of shape `(5, 2)` (5 rows, 2 columns):

* **Row axis (`dim = 0`)** = the `5` positions (`t = 0..4`).
* **Column axis (`dim = 1`)** = the `2` channels.

Calling `torch.mean(xprev, 0)` averages **down the rows (`dim = 0`)** for each column separately:

* Column 0 average = mean of `[0.18, 0.32, -0.85, 0.60, -0.22]`
* Column 1 average = mean of `[-0.47, 0.11, 1.24, -0.15, 0.90]`

That squashes the `5` rows down into **one single row of `2` numbers**,
shape `(2,)`, which gets saved into `xbow[0, 4]`
the summary of position `4` and everything before it.
"""

# why b is not present in xprev
"""
Indexing x[b, ...] with a single integer b picks one batch item at a time instead of keeping a range of items.
Because you are only looking at that one item on the current loop pass, the batch axis collapses out of xprev.
That leaves only the time rows (t + 1) and channel columns (C), making xprev 2D instead of 3D.
"""


# bow - bag of words
xbow = torch.zeros((B, T, C))
for b in range(B):  # loops through all sequences (batch)
    for t in range(
        T
    ):  # inside one sequence (batch), loop through each character position
        xprev = x[
            b, : t + 1
        ]  # grab all tokens from the start up to the current spot, (t,C)
        xbow[b, t] = torch.mean(xprev, 0)


# --------------------------------------------------------------------------------------------------------------------
# 3. Version 2: Matrix Multiplication with Lower Triangular Matrix (torch.tril)
# --------------------------------------------------------------------------------------------------------------------

# explanation of the code
"""
Let's use a tiny example so you can see every number:

* **`B = 2`** (2 batch items)
* **`T = 3`** (3 time steps / positions: `0, 1, 2`)
* **`C = 2`** (2 channels)

---

### 1. What `torch.tril` and `wei` do

`torch.ones(3, 3)` starts as a `3x3` box of `1`s.
`torch.tril(...)` keeps the **lower triangle** and turns everything above the diagonal into `0`s:

tril = [[1., 0., 0.],
        [1., 1., 0.],
        [1., 1., 1.]]

Why? Because row `t` should only look at positions `0..t` (the past + now), never future columns (`0`s block the future).

Next, `wei.sum(1, keepdim=True)` adds across each row (`dim=1`), keeping shape `(3, 1)`:

* Row 0 sum = `1`
* Row 1 sum = `2`
* Row 2 sum = `3`

Dividing `wei` by those row sums turns each row into **averaging weights** (each row sums to `1.0`):


wei = [[1.00, 0.00, 0.00],    # 100% of step 0
       [0.50, 0.50, 0.00],    # 50% step 0 + 50% step 1
       [0.33, 0.33, 0.33]]    # 33% each of steps 0, 1, 2

---------------------------------------------------------------------------------------------------------------------------------

### 2. How `(T, T)` becomes `(B, T, T)` in `wei @ x`

In PyTorch, `@` (`torch.matmul`) treats **3D tensors as a batch of 2D matrices** along the first axis (`B`).

When you do `(3, 3) @ (2, 3, 2)`:

* `x` has **2** matrices (`B = 2`), each of size `(3, 2)`.
* `wei` is only **2D** `(3, 3)` it doesn't have a `B` dimension yet.

PyTorch **broadcasts** (copies) `wei` across the `B` dimension so there is one copy of `wei` for each batch item:

* Batch `0` gets its own `(3, 3)` `wei`
* Batch `1` gets its own `(3, 3)` `wei`

So conceptually, `wei` acts like a `(2, 3, 3)` tensor, and PyTorch multiplies each batch item independently:

* `(3, 3) @ (3, 2)` -> `(3, 2)` for batch `0`
* `(3, 3) @ (3, 2)` -> `(3, 2)` for batch `1`

Stacking both back together gives **`(2, 3, 2)`** (`(B, T, C)`).

---

### 3. Concrete Numbers Example

Suppose for **batch item `b = 0**`, `x[0]` (shape `(3, 2)`) is:

* `t = 0`: `[2.0, 4.0]`
* `t = 1`: `[6.0, 8.0]`
* `t = 2`: `[10.0, 12.0]`

Multiply `wei @ x[0]`:

* **Row `t = 0**` (`[1.0, 0.0, 0.0]`):
`1.0 * [2, 4]` = **`[2.0, 4.0]`** (average of step 0)
* **Row `t = 1**` (`[0.5, 0.5, 0.0]`):
`0.5 * [2, 4] + 0.5 * [6, 8]` = `[1, 2] + [3, 4]` = **`[4.0, 6.0]`** (average of steps 0..1)
* **Row `t = 2**` (`[1/3, 1/3, 1/3]`):
`1/3 * ([2, 4] + [6, 8] + [10, 12])` = `1/3 * [18, 24]` = **`[6.0, 8.0]`** (average of steps 0..2)

Exact same running average as the two `for` loops—just done in one clean matrix multiply!
"""

wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(
    1, keepdim=True
)  # sum all columns along rows and keep the dimensions
xbow2 = (
    wei @ x
)  # (T, T) @ (B, T, C) -> pytorch will convert it into (B, T, T) so final result becomes -> (B, T, C)

# --------------------------------------------------------------------------------------------------------------------
# 4. Version 3: Softmax Normalization of Causal Mask (-inf Trick)
# --------------------------------------------------------------------------------------------------------------------

"""
softmax will exponentiate all the terms and then divide them by the sum
"""

tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T, T))
wei = wei.masked_fill(
    tril == 0, float("-inf")
)  # turn all zeros into -inf so tokens from the past cannot communicate with the future ones
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x
torch.allclose(xbow, xbow3)

# idea behind '-inf'
"""
Where it comes from:
    PyTorch tensor masking (masked_fill) paired with negative infinity (float('-inf')).

Why:
    Future positions must get zero weight after normalization.
    If you just set future scores to 0 before softmax, exp(0) = 1.0
    which would still give future tokens weight!
    Setting forbidden positions to -inf makes exp(-inf) = 0.0,
    completely blocking future tokens from leaking into the current token.
"""

# --------------------------------------------------------------------------------------------------------------------
# 5. Version 4: Self-Attention (Data-Dependent Keys, Queries & Values)
# --------------------------------------------------------------------------------------------------------------------

# why self-attention is needed
"""
In Versions 1-3, wei was fixed and blind to token content:
    Every sequence in the batch got the exact same weights (1/1, 1/2 + 1/2, 1/3 + 1/3 + 1/3).
    A vowel, a consonant, a space, or punctuation all averaged earlier tokens using the exact same rigid formula.
    Self-attention fixes that by making the weights data-dependent
    different tokens can pay different amounts of attention to different earlier tokens based on what they actually are.
"""

# what does the key = nn.Linear(C, head_size, bias=False) do?
"""
That tells PyTorch:
    Take C (2) numbers in (each token's current feature vector in x).
    Output head_size (4) numbers out (the new key vector for that token).
"""

# wei = q @ k.transpose(-2,-1) # (B, T, 16) @ (B, 16, T)
# why transpose?
"""
Because `@` (`torch.matmul`) requires the **inner dimensions to match**
and you want a **`(T, T)` grid** of dot products between every query and every key.

Right now, both `q` and `k` have shape **`(B, T, head_size)`** (say `(1, 3, 4)`):

* Each row (`T = 3`) is a token.
* Each column (`head_size = 4`) is one of the 4 numbers in that token's vector.

If you tried `q @ k` without transposing:
`(1, 3, 4) @ (1, 3, 4)` -> **Crash!** The inner dimensions are `4` and `3`, which don't match.

When you call `k.transpose(-2, -1)`:

* `-1` is the last dimension (`head_size = 4`)
* `-2` is the second-to-last dimension (`T = 3`)

Swapping those two turns `k` from `(1, 3, 4)` into **`(1, 4, 3)`**:

* Now the rows (`4`) are the vector features.
* The columns (`3`) are the 3 tokens (`t = 0, 1, 2`).

Now `q @ k.transpose(-2, -1)` is **`(1, 3, 4) @ (1, 4, 3)`**:

* Inner dimensions match (`4` and `4` we multiply and sum across those 4 numbers).
* Outer dimensions give **`(1, 3, 3)`** (`(B, T, T)`), where cell `[row t, col s]` is literally **query `t` dot key `s**`.


Look at the **last two numbers** of each shape (the inner dimensions for matrix multiplication):

* Left tensor `q`: `(1, 3, 4)` -> last number is **`4`**
* Right tensor `k.transpose(-2, -1)`: `(1, 4, 3)` -> second-to-last number is **`4`**

They **do** match: **`4` and `4**`.

What tripped you up is probably looking at the **middle** numbers (`3` and `4` side by side across the `@` symbol):

```text
(1,  3,  4)   @   (1,  4,  3)
        ▲               ▲
        └─── inner 4 ───┘

```

In `(A, B, C) @ (A, C, D)`, the inner pair being multiplied together is
    **`C` and `C**` (the rightmost number of the left matrix, and the middle/row number of the right matrix).
    Here, both of those are **`4`**.

Then those `4`s get summed out, leaving the outer dimensions **`3` and `3**` -> `(1, 3, 3)`.
"""

head_size = 16
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)
k = key(x)  # (B, T, 16)
q = query(x)  # (B, T, 16)
wei = q @ k.transpose(-2, -1)  # (B, T, 16) @ (B, 16, T)

tril = torch.tril(torch.ones(T, T))
# wei = torch.zeros((T, T))
wei = wei.masked_fill(
    tril == 0, float("-inf")
)  # turn all zeros into -inf so tokens from the past cannot communicate with the future ones
wei = F.softmax(wei, dim=-1)

v = value(x)
out = wei @ v

# print(out.shape)
