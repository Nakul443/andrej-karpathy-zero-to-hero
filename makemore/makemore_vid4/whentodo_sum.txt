You don't have to guess—**shapes** tell you when to `.sum(...)`, and **`torch.ones_like(...)` is optional** (it's never strictly required in these expressions).

---

### 1. How to Know When to Do `.sum(...)` (and Which Dimension)

Compare the shape of the **gradient you currently have** with the shape of the **forward variable you are differentiating with respect to**:

* **Same shape?** No `.sum(...)` needed.
* Example: `bndiff2` is `(32, 64)` and `bndiff` is `(32, 64)` $\rightarrow$ elementwise (`* 2 * bndiff`), no sum.


* **Current gradient has MORE dimensions/size than the target variable?** Sum out the **extra** axis!
* Target is `(1, 64)` (1 row, 64 cols) and incoming gradient is `(32, 64)` (32 rows, 64 cols) $\rightarrow$ axis `0` was broadcast in the forward pass, so **`.sum(0, keepdim=True)`** collapses `32` back to `1` while keeping the `1` dimension (`keepdim=True`).
* Target is `(32, 1)` (32 rows, 1 col) and incoming gradient is `(32, 27)` (32 rows, 27 cols) $\rightarrow$ axis `1` was broadcast in the forward pass, so **`.sum(1, keepdim=True)`** collapses `27` back to `1` while keeping `keepdim=True`.
* Target is `(27,)` or `(64,)` (1D bias vector) and incoming gradient is `(32, 27)` or `(32, 64)` $\rightarrow$ axis `0` was broadcast, so **`.sum(0)`** collapses `32` rows into a 1D vector.



#### Why `keepdim=True`?

Use `keepdim=True` whenever the forward variable kept a `1` in that dimension—like `bnmeani` `(1, 64)`, `bnvar` `(1, 64)`, `bngain` `(1, 64)`, `bnbias` `(1, 64)`, `counts_sum` `(32, 1)`, or `logit_maxes` `(32, 1)`. Dropping `keepdim=True` turns `(1, 64)` into `(64,)`, which can fail `cmp(...)` shape checks or surprise you in later broadcasting.

---

### 2. When to Do `torch.ones_like(...)`

**Short answer: Almost never—it's just a visual aid.**

In PyTorch, broadcasting already expands smaller tensors to match larger ones:

* `dbnvar * (1.0 / (n - 1)) * torch.ones_like(bndiff2)` gives the **exact same tensor** as `dbnvar * (1.0 / (n - 1))`.
* `dcounts += torch.ones_like(counts) * dcounts_sum` gives the **exact same tensor** as `dcounts += dcounts_sum`.
* `dhprebn += 1.0/n * torch.ones_like(hprebn) * dbnmeani` gives the **exact same tensor** as `dhprebn += (1.0/n) * dbnmeani` (when `dbnmeani` has shape `(1, 64)`).

Use `torch.ones_like(x)` **only while learning** if seeing a `(32, 64)` or `(32, 27)` tensor of `1`s helps you picture "every single element of `x` gets this term." Once the shape logic clicks, you can drop `torch.ones_like(...)` to keep your code clean and avoid extra memory allocations.

---

### Quick Cheat Sheet

| Forward Op | Target Shape | Grad Shape Before Sum | Backprop Action |
| --- | --- | --- | --- |
| `x - row_vec` (`(32,27) - (32,1)`) | `(32, 1)` | `(32, 27)` | `.sum(1, keepdim=True)` |
| `col_vec.sum(0, keepdim=True)` | `(1, 64)` | `(32, 64)` | `.sum(0, keepdim=True)` |
| `mat @ vec + bias` (`(32,64) + (64,)`) | `(64,)` | `(32, 64)` | `.sum(0)` |
| `a * b` (same shape `(32, 64)`) | `(32, 64)` | `(32, 64)` | No sum needed |