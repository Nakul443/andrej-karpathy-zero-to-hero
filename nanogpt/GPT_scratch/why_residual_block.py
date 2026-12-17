# --------------------------------------------------------------------------------------------------------------------
# 1. Plain-English Concept: output = x + f(x)
# --------------------------------------------------------------------------------------------------------------------

"""
Fair enough—let's strip out all the jargon and look at just **one** thing with real numbers.

### The Whole Idea in Plain Words

Imagine you have a list of numbers `x`, and you pass it through some layer `f(x)`.
Instead of throwing `x` away and keeping **only** `f(x)`, you **add them together**:

$$\text{output} = x + f(x)$$

That `+` is the **residual connection** (also called a **skip connection**).
"""

# --------------------------------------------------------------------------------------------------------------------
# 2. Concrete Example With Numbers
# --------------------------------------------------------------------------------------------------------------------

"""
### Example With Numbers

Suppose your input is just one small list of 3 numbers:

* `x = [10, 20, 30]`

Suppose your layer `f(x)` outputs:

* `f(x) = [1, -2, 5]`

Without `+ x`, the result is just `[1, -2, 5]`.
**With `+ x**`, the result is:

* `[10, 20, 30] + [1, -2, 5] = [11, 18, 35]`

Think of `x` as the **original baseline** (`[10, 20, 30]`), and `f(x)` as a **small tweak/change** (`[1, -2, 5]`) added on top of it.
"""

# --------------------------------------------------------------------------------------------------------------------
# 3. Why Do We Add x Back In? (Gradient Highway)
# --------------------------------------------------------------------------------------------------------------------

"""
### Why Do We Add `x` Back In?

1. **If `f(x)` is still learning and outputs `0`s:**
`[10, 20, 30] + [0, 0, 0] = [10, 20, 30]`. The original data passes through untouched instead of getting wiped out to zeros.
2. **During training (`loss.backward()`):**
Because there is a direct `+` path, error signals (`gradients`) have an easy shortcut backward through the network instead of getting squeezed through every single layer.
"""

# --------------------------------------------------------------------------------------------------------------------
# 4. Architecture Diagram Reference
# --------------------------------------------------------------------------------------------------------------------

"""
### What Those Two Pictures Were Showing

* **First picture (`image_555e93.png`):** Just different ways people wired that `+` (addition) and normalization/layers around it in neural networks.


* **Second picture (`image_555e97.png`):** The curved arrows looping around the boxes (`Multi-Head Attention` and `Feed Forward`) are that exact same `+` shortcut in a Transformer.

"""
