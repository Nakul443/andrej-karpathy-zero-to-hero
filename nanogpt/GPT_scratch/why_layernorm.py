# --------------------------------------------------------------------------------------------------------------------
# 1. LayerNorm vs. BatchNorm & Pre-Norm Architecture
# --------------------------------------------------------------------------------------------------------------------

"""
B. nn.LayerNorm(n_embd) and "Pre-Norm"
    In Block, you added self.ln1 and self.ln2,
    and in BigramLanguageModel.blocks,
    you added a final nn.LayerNorm(n_embd) at the end of the stack

What LayerNorm does:
    For each single token (across its n_embd numbers, one token at a time),
    it normalizes those numbers so they have roughly mean 0 and standard deviation 1,
    then scales/shifts them using two small learnable parameters (gamma and beta).

Why LayerNorm instead of BatchNorm?
    BatchNorm normalizes across the batch (B) and tokens for each feature,
    which behaves awkwardly with variable-length sequences and during token-by-token generation.
    LayerNorm looks only within one token's n_embd vector, so every token is normalized cleanly on its own.

Why "pre-norm" (self.ln1(x) before self.sa(...))?
    Putting LayerNorm right before each sub-layer keeps the main residual path (x + ...)
    clean and stabilizes the inputs entering attention and feed-forward layers.

"""

# --------------------------------------------------------------------------------------------------------------------
# 2. Final LayerNorm before Language Model Head
# --------------------------------------------------------------------------------------------------------------------

# C. Final nn.LayerNorm(n_embd) in self.blocks
"""
What it does: Normalizes x one last time right after all Blocks finish,
just before self.lm_head(x) turns features into logits.

Why: Gives the final lm_head layer clean, evenly scaled features to make predictions from.

"""

# --------------------------------------------------------------------------------------------------------------------
# 3. Scaled Dot-Product Scaling Factor (1 / sqrt(head_size))
# --------------------------------------------------------------------------------------------------------------------

# D. k.shape[-1] ** -0.5 in Head.forward
"""

What it does:
    Scales q @ k.transpose(-2, -1) by 1 / sqrt(head_size) instead of 1 / sqrt(C).

Why:
    q and k have width head_size (for example 8 when n_embd = 32 and n_head = 4),
    so k.shape[-1] is the exact dimension of the dot product being summed.
"""

# --------------------------------------------------------------------------------------------------------------------
# 4. Self-Attention (Gathering) vs. FeedForward (Thinking)
# --------------------------------------------------------------------------------------------------------------------

# step by step flow of self-attention + feedforward
"""

`FeedForward` is there so **each token can process/transform the information
it gathered** before moving to the next step.

Think of the two parts inside a `Block` like this:

    * **Self-Attention (`sa`) = Gathering / Looking around:**
        Token `t` looks back at earlier tokens (`0..t`) and pulls in clues from them.
    * **FeedForward (`ffwd`) = Thinking / Processing on its own:**
        Once token `t` has those clues in its vector,
        `FeedForward` runs that vector through a small neural network (`Linear -> ReLU -> Linear`)
        to combine and reshape those clues into a more useful representation for that specific token.


### Quick Example With Numbers

Suppose at position `t = 1`,
self-attention gathered clues that gave the token `[1.0, 2.0, -1.0, 0.5]`.

* Self-attention already finished **bringing info from other positions**.
* `FeedForward` takes **just this one vector** (`[1.0, 2.0, -1.0, 0.5]`),
    widens it (`4` -> `16`), applies `ReLU` (zeroing out `-1.0`), and shrinks it back (`16` -> `4`)
    so the model can learn non-linear combinations of those features.

Without `FeedForward`,
the model would only be doing linear combinations and attention lookups
`FeedForward` adds the per-token non-linear "thinking" step between blocks.
"""
