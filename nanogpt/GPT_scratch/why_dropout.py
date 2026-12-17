# --------------------------------------------------------------------------------------------------------------------
# 1. Concept: Random Zeroing & Scaling (Preventing Feature Co-adaptation)
# --------------------------------------------------------------------------------------------------------------------

"""
**Dropout** (`nn.Dropout(dropout)` with `dropout = 0.2` in your code)
    is a training trick that **randomly sets a fraction of numbers in a tensor to `0**`
    during each training step, while scaling the remaining numbers up so the average magnitude stays consistent.

### Why Use It?

When a neural network has lots of parameters,
it can start **memorizing** specific training examples or
leaning too heavily on a single pathway/feature instead of learning general patterns
that work on unseen text (`val_data`).
Randomly zeroing out `20%` (`0.2`) of entries during training forces different neurons/channels
to share the job and prevents overfitting.
"""

# --------------------------------------------------------------------------------------------------------------------
# 2. Concrete Example With Numbers (dropout = 0.2, Scale: 1.25)
# --------------------------------------------------------------------------------------------------------------------

"""
### Example With Numbers (`dropout = 0.2`)

Suppose a tensor has 5 numbers:


input = [10.0, 20.0, 30.0, 40.0, 50.0]


During **training** (`model.train()`), with `dropout = 0.2`,
roughly `20%` of entries are randomly dropped (`0.0`),
and the kept ones are scaled up by `1 / (1 - 0.2) = 1 / 0.8 = 1.25`
so the overall sum/scale doesn't drop:
    output = [12.5, 0.0, 37.5, 50.0, 62.5]   # '20.0' got dropped to 0.0; kept values * 1.25


*(Which exact entries get zeroed changes randomly on every forward pass during training.)*
"""

# --------------------------------------------------------------------------------------------------------------------
# 3. Training vs. Evaluation Mode (model.train() vs model.eval())
# --------------------------------------------------------------------------------------------------------------------

"""
During **evaluation / text generation** (`model.eval()`),
**nothing is dropped**
every number passes straight through unchanged (`[10.0, 20.0, 30.0, 40.0, 50.0]`),
so predictions during generation are deterministic and use the full capacity of the network.
"""

# --------------------------------------------------------------------------------------------------------------------
# 4. Placement in Architecture (MultiHeadAttention & FeedForward Output)
# --------------------------------------------------------------------------------------------------------------------

"""
### Where You Added It in Your Code

1. **`MultiHeadAttention`:** `self.dropout(self.proj(out))`
    randomly drops elements right after projecting the concatenated multi-head output back to `n_embd`.
2. **`FeedForward`:** Inside `self.net` at the very end (`nn.Dropout(dropout)`)
    randomly drops elements of the feed-forward output right before it gets added back in `x + self.ffwd(self.ln2(x))`.

    
*(Note: Because `dropout` is a PyTorch module with `.train()` and `.eval()` behavior,
remember to call `m.eval()` when generating text so `nn.Dropout` stops randomly zeroing things out during sampling.)*
"""
