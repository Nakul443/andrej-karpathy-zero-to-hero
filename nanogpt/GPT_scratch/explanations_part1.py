
'''
all explanations are here to reduce the actual code file size
'''



#-----------------------------------------------------------------------------------------------------------------------------
# working of an encoder
#-----------------------------------------------------------------------------------------------------------------------------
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

#-----------------------------------------------------------------------------------------------------------------------------
# # different types of tokenizers and how it would affect the working
#-----------------------------------------------------------------------------------------------------------------------------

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

#-----------------------------------------------------------------------------------------------------------------------------
# explanation of get_batch
# ix = torch.randint(len(data) - block_size, (batch_size,))
#-----------------------------------------------------------------------------------------------------------------------------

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


#-----------------------------------------------------------------------------------------------------------------------------
# how get_batch works
#-----------------------------------------------------------------------------------------------------------------------------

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
    The resultant length will be: batch_size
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

#-----------------------------------------------------------------------------------------------------------------------------
# Why did we add token_embedding and pos_embedding
# the need of having so many things separately
#-----------------------------------------------------------------------------------------------------------------------------

'''
Let's slow down and trace this with real numbers so nothing feels abstract or hand-wavy.

Suppose we have a tiny vocabulary of **3 characters**:

* `0` = `'a'`
* `1` = `'b'`
* `2` = `'c'`

And suppose our input sequence (`idx`) is **4 characters long** (`T = 4`, `B = 1`):
`idx = [[0, 1, 0, 2]]` -> which spells **`"abac"`**.

Look closely at **position 0** and **position 2**:

* At **position `t = 0**`, the character is `'a'` (ID `0`).
* At **position `t = 2**`, the character is **also `'a'**` (ID `0`).

---

### What Step A (`tok_emb`) Does — And What It Misses

`token_embedding_table` is a lookup table that only asks: **"Given token ID `k`, what is the vector for this character?"**

Suppose each character has a `3` number vector (`n_embd = 3`) in `token_embedding_table`:

* ID `0` (`'a'`): `[10.0, 20.0, 30.0]`
* ID `1` (`'b'`): `[1.0, 2.0, 3.0]`
* ID `2` (`'c'`): `[5.0, 5.0, 5.0]`

When we run `tok_emb = self.token_embedding_table(idx)` on `[[0, 1, 0, 2]]`, we get shape `(1, 4, 3)`:

* **Slot `t = 0**` (char `'a'`, ID `0`): **`[10.0, 20.0, 30.0]`**
* **Slot `t = 1**` (char `'b'`, ID `1`): **`[1.0, 2.0, 3.0]`**
* **Slot `t = 2**` (char `'a'`, ID `0`): **`[10.0, 20.0, 30.0]`**
* **Slot `t = 3**` (char `'c'`, ID `2`): **`[5.0, 5.0, 5.0]`**

Look at **Slot `0**` and **Slot `2**`:
Their vectors are **100% identical** (`[10.0, 20.0, 30.0]`).

Why? Because `token_embedding_table` **only looks at the token ID (`0`)**.
It does not receive the position number (`0` vs. `2`) anywhere in its input.
So to `tok_emb`, the `'a'` at index `0` and the `'a'` at index `2` are indistinguishable twins.

----------------------------------------------------------------------------------------------------------------------

### What Step B (`pos_emb`) Adds

`position_embedding_table` is a **second** lookup table.
Instead of looking up character IDs,
it looks up **position numbers** (`0, 1, 2, ..., T-1`) created by `torch.arange(T)`.

Suppose `position_embedding_table` currently holds these `3` number vectors for positions `0, 1, 2, 3`:

* **Position `0`:** `[0.1, 0.0, 0.0]`
* **Position `1`:** `[0.0, 0.2, 0.0]`
* **Position `2`:** `[0.0, 0.0, 0.3]`
* **Position `3`:** `[0.4, 0.4, 0.4]`

So `pos_emb` has shape `(4, 3)` one `3`-number tag for each position in the window.

-----------------------------------------------------------------------------------------------------------------------

### What Happens When You Add Them: `x = tok_emb + pos_emb`

Now PyTorch adds `tok_emb` and `pos_emb` element by element at every position:

* **Slot `t = 0` (`'a'` at position 0):**
`[10.0, 20.0, 30.0] + [0.1, 0.0, 0.0]` = **`[10.1, 20.0, 30.0]`**
* **Slot `t = 1` (`'b'` at position 1):**
`[1.0, 2.0, 3.0] + [0.0, 0.2, 0.0]` = **`[1.0, 2.2, 3.0]`**
* **Slot `t = 2` (`'a'` at position 2):**
`[10.0, 20.0, 30.0] + [0.0, 0.0, 0.3]` = **`[10.0, 20.0, 30.3]`**
* **Slot `t = 3` (`'c'` at position 3):**
`[5.0, 5.0, 5.0] + [0.4, 0.4, 0.4]` = **`[5.4, 5.4, 5.4]`**

Look at the two `'a'`s now:

* Slot `0`'s `'a'` is **`[10.1, 20.0, 30.0]`**
* Slot `2`'s `'a'` is **`[10.0, 20.0, 30.3]`**

They **still share the same core `'a'` values** (around `10, 20, 30`),
so the model still knows both are `'a'`,
**but they now have different position fingerprints** (`+0.1` in slot 0 vs. `+0.3` in slot 2).

------------------------------------------------------------------------------------------------------------

### Why This Actually Matters (Two Reasons)

1. **Right now (even before attention):**
    In `forward`, `x` goes into `self.lm_head(x)`.
    Because `x` at position `0` and `x` at position `2` have different numbers,
    `lm_head` can learn different weights depending on *where* a token sits in the `block_size` window
    for example, what tends to appear near the start of a chunk (`pos 0`) versus later in the chunk.
2. **Next in Karpathy's tutorial (when self-attention is added):**
    Self-attention lets tokens look back at earlier tokens in the sequence (`xbow` / attention weights).
    Without position embeddings, if you shuffled two tokens'
    positions or compared a token at spot `1` vs. spot `6`,
    the attention mechanism wouldn't know *which* spot came where from the token embeddings alone.
    Adding `pos_emb` bakes **position** directly into the vector `x` that flows into every layer.

### Why Not Just Put Position Inside `token_embedding_table` Instead?

Because `token_embedding_table` is indexed by **character ID (`0..64`)**,
and there are `1,000,000+` characters in the text—not `8` positions.
Keeping `position_embedding_table` separate with size `block_size` (`8`) means:

* Every character gets **one** shared meaning vector regardless of how many times it appears in the book.
* Every position (`0` through `7`) gets **one** shared position vector regardless of which character is sitting there.
* Adding them (`tok_emb + pos_emb`) combines **what** + **where** into a single vector of the exact same size (`n_embd = 32`) so the rest of the model only has to deal with one tensor `x`.
'''



#-----------------------------------------------------------------------------------------------------------------------------
# # flow of the forward function in bigramLanguageModel Class
#-----------------------------------------------------------------------------------------------------------------------------

"""
Suppose idx comes in with shape (B, T) = (4, 8) (4 sequences, 8 tokens each, n_embd = 32, vocab_size = 65):
    1. tok_emb = self.token_embedding_table(idx) -> shape (4, 8, 32)
        What happens: Every token ID in idx grabs its 32-number feature row.
        Why: Gives each character a richer representation than a single ID.
    2. pos_emb = self.position_embedding_table(torch.arange(T, device=device)) -> shape (8, 32)
        What happens: torch.arange(T) makes [0, 1, 2, 3, 4, 5, 6, 7], and each position index gets its own 32-number vector.
        Why: Lets the model tell apart the same character at different positions (e.g., 'a' at index 0 vs. index 6).
    3. x = tok_emb + pos_emb -> shape (4, 8, 32)
        What happens: PyTorch adds pos_emb (8, 32) to each of the 4 sequences in tok_emb (4, 8, 32).
        Why: Combines "which character is this?" with "where is it sitting?" into one starting vector x for each spot.
    4. logits = self.lm_head(x) -> shape (4, 8, 65)
        What happens: nn.Linear(32, 65) turns each 32-number vector into 65 raw scores (one per vocab character).
        Why: cross_entropy and softmax need scores across all 65 possible next characters.
    5. If targets is None (like during generate):
        loss = None, and it returns (logits, None).
        No grading needed while just generating text.
    6. If targets is passed (like during training):
        logits is reshaped from (4, 8, 65) to (32, 65), and targets from (4, 8) to (32,).
        Why: F.cross_entropy expects a flat list of 32 predictions ((32, 65)) and 32 right answers((32,)),
            then averages their error into a single loss number so backpropagation can update the weights.
"""


#-----------------------------------------------------------------------------------------------------------------------------
# example of how def generate() loop works
#-----------------------------------------------------------------------------------------------------------------------------

'''
        Let's keep it super simple, bro. Pretend we only have 3 characters in our vocab (`C = 3`):
        so we'll predict one from 3 characters in each iteration

            * `0` = `'a'`
            * `1` = `'b'`
            * `2` = `'c'`

        We have 1 batch row (`B = 1`), starting with `'a'` (`idx = [[0]]`, shape `(1, 1)`), and we want `max_new_tokens = 2`.

        -----------------------------------------------------------------------------------------------------------------------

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

        ---------------------------------------------------------------------------------------------------------------------------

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

#-----------------------------------------------------------------------------------------------------------------------------
# what the head class does
#-----------------------------------------------------------------------------------------------------------------------------

'''
Let's go line by line through `Head` using simple, direct words and tiny numbers so you can see every single step.

First, notice one small detail in the comments in your snippet:

* `x` comes in with shape `(B, T, n_embd)` (or `(B, T, C)` if `C == n_embd`).
* `key`, `query`, and `value` output **`head_size`** numbers per token, not `C`
    so `k`, `q`, and `v` have shape **`(B, T, head_size)`** (let's call that `H` so we don't confuse it with `C`).

-----------------------------------------------------------------------------------------------------------------------------

### Tiny Numbers Setup

Suppose:

* **`B = 1`** (1 sequence)
* **`T = 3`** (3 positions: `t = 0, 1, 2`)
* **`n_embd = 2`** (each input token in `x` has **2** numbers)
* **`head_size = 2`** (let's use `2` instead of `16` so numbers stay small and easy to read)

Suppose `x` (shape `(1, 3, 2)`) is:

* `t = 0`: `[1.0, 0.0]`
* `t = 1`: `[0.0, 2.0]`
* `t = 2`: `[1.0, 1.0]`

-----------------------------------------------------------------------------------------------------------------------------

### Line-by-Line Explanation of `__init__`

#### 1. `self.key = nn.Linear(n_embd, head_size, bias=False)`

* **What it does:** Creates a linear layer that takes `n_embd` (`2`) numbers in and outputs `head_size` (`2`) numbers out.
* **Why:** Turns each token into a **key** vector — meaning *"here is what kind of info I hold."*

#### 2. `self.query = nn.Linear(n_embd, head_size, bias=False)`

* **What it does:** Creates a second linear layer (`2` in -> `2` out) with its own separate weights.
* **Why:** Turns each token into a **query** vector — meaning *"here is what I am looking for from earlier tokens."*

#### 3. `self.value = nn.Linear(n_embd, head_size, bias=False)`

* **What it does:** Creates a third linear layer (`2` in -> `2` out) with its own separate weights.
* **Why:** Turns each token into a **value** vector
    meaning *"if you pay attention to me, here is the actual content I pass along to you."*
    (Earlier, we passed `x` directly as a shortcut; now `value(x)` gives each token a dedicated message vector to share.)

#### 4. `self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))`

* **What it does:** Makes a lower-triangular grid of `1`s and `0`s of size `(block_size, block_size)`
    and saves it on the module as `self.tril`.
* **Why:**
    * `tril` blocks future tokens (`0`s above the diagonal) so token `t` can only read tokens `0..t`.
    * `register_buffer` tells PyTorch:
        *"Keep this tensor with the model (and move it to GPU/CPU with `.to(device)`),
        **but do not treat it as a learnable weight**
        never update `tril` with gradients."*

--------------------------------------------------------------------------------------------------------------------------------

### Line-by-Line Explanation of `forward(self, x)`

#### 5. `B, T, C = x.shape`

* **What it does:** Reads the dimensions of `x` (`(1, 3, 2)` -> `B=1, T=3, C=2`).
* **Why:** We need `T` so we know how big the current sequence is
    (for example, during text generation `T` starts at `1`, then becomes `2`, `3`, etc.).

#### 6. `k = self.key(x)` and `q = self.query(x)`

* **What it does:** Runs every token's `2` numbers in `x` through `key` and `query`.
* **Shape:** `(1, 3, 2)` (in general `(B, T, head_size)`).
* **Example:** Suppose after `key` and `query`, for our 3 tokens we get:
* **Keys (`k`):**
* `t = 0`: `[1.0, 0.0]`
* `t = 1`: `[0.0, 1.0]`
* `t = 2`: `[1.0, 1.0]`


* **Queries (`q`):**
* `t = 0`: `[1.0, 0.0]`
* `t = 1`: `[0.0, 1.0]`
* `t = 2`: `[1.0, 1.0]`


#### 7. `wei = q @ k.transpose(-2, -1) * C**-0.5`

* **What it does:**
1. `k.transpose(-2, -1)` swaps the last two axes of `k`, turning `(1, 3, 2)` into `(1, 2, 3)`.
2. `q @ k.transpose(-2, -1)` multiplies `(1, 3, 2) @ (1, 2, 3)` to get a `(1, 3, 3)` grid of **dot products** (`q_row · k_col`).
3. `* C**-0.5` multiplies every score by 1/sqrt(C) (scaling down the numbers).


* **Why scale (`* C**-0.5`, or in standard attention `* head_size**-0.5`):**
    When vectors have many numbers, dot products can become large (`+10`, `-15`, etc.).
    Huge numbers fed into `softmax` push probabilities almost all to `1.0` and `0.0`,
    making gradients tiny and hard to train.
    Scaling keeps the numbers moderate.
* **Example with our numbers (`C = 2`, so `2**-0.5` approx 0.707):**
Raw `q @ k.T` for the `3` tokens:
* Row `t = 0` (`q0 = [1, 0]`): dot with `k0=[1,0]` is `1`, `k1=[0,1]` is `0`, `k2=[1,1]` is `1` $\rightarrow$ `[1, 0, 1]`
* Row `t = 1` (`q1 = [0, 1]`): dot with `k0=[1,0]` is `0`, `k1=[0,1]` is `1`, `k2=[1,1]` is `1` $\rightarrow$ `[0, 1, 1]`
* Row `t = 2` (`q2 = [1, 1]`): dot with `k0=[1,0]` is `1`, `k1=[0,1]` is `1`, `k2=[1,1]` is `2` $\rightarrow$ `[1, 1, 2]`


Multiply by `0.707`:
wei = [[0.71, 0.00, 0.71],
       [0.00, 0.71, 0.71],
       [0.71, 0.71, 1.41]]


#### 8. `wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))`

* **What it does:**
    Takes the top-left `T x T` slice of `self.tril` (`3x3` here),
    finds everywhere it equals `0` (future spots above the diagonal),
    and sets those entries in `wei` to `-inf`.
* **Why:**
    Even though step 7 calculated compatibility scores with future tokens
    (`t = 1, 2` for row `0`, and `t = 2` for row `1`),
    future tokens are not allowed to be seen yet.
* **Example:**
wei = [[0.71, -inf, -inf],
       [0.00, 0.71, -inf],
       [0.71, 0.71, 1.41]]

#### 9. `wei = F.softmax(wei, dim=-1)`

* **What it does:**
    Across each row (`dim=-1`),
    exponentiates every number (`exp(val)`) and divides by the row's sum.

* **Why:**
    Turns raw scores into clean **weights between `0` and `1` that add up to `1.0` per row**,
    while `-inf` becomes `exp(-inf) = 0.0`.

* **Example:**
* **Row 0** (`[0.71, -inf, -inf]`): `exp(0.71) ≈ 2.03`, others `0` -> **`[1.00, 0.00, 0.00]`** (only sees `t = 0`)
* **Row 1** (`[0.00, 0.71, -inf]`): `exp(0) = 1.00`, `exp(0.71) ≈ 2.03`, sum `= 3.03` -> **`[0.33, 0.67, 0.00]`** (33% from `t=0`, 67% from `t=1`, 0% from `t=2`)
* **Row 2** (`[0.71, 0.71, 1.41]`): `exp` values are `~2.03, ~2.03, ~4.10`, sum `= 8.16` -> **`[0.25, 0.25, 0.50]`** (25% from `t=0`, 25% from `t=1`, 50% from `t=2`)


#### 10. `v = self.value(x)`

* **What it does:**
    Passes `x` (shape `(1, 3, 2)`) through `self.value` to get the **value** vectors (shape `(1, 3, 2)`).
* **Example:** Suppose `v` is:
* `t = 0`: `[2.0, 0.0]`
* `t = 1`: `[0.0, 3.0]`
* `t = 2`: `[4.0, 2.0]`


#### 11. `out = wei @ v` and `return out`

* **What it does:**
    Multiplies `wei` (shape `(1, 3, 3)`) by `v` (shape `(1, 3, 2)`) to get `out` (shape `(1, 3, 2)`), and returns `out`.
* **Why:**
    Each row of `wei` blends the **value** vectors of allowed tokens (`0..t`)
    into a single updated vector for position `t`.
* **Example:**
* **Output at `t = 0**` (`1.00 * [2, 0]`): **`[2.00, 0.00]`**
* **Output at `t = 1**` (`0.33 * [2, 0] + 0.67 * [0, 3]`): **`[0.66, 2.01]`**
* **Output at `t = 2**` (`0.25 * [2, 0] + 0.25 * [0, 3] + 0.50 * [4, 2]`): **`[2.50, 1.75]`**

Now each token position has a new vector that carries its own message plus weighted information from earlier tokens it matched with.
'''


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

