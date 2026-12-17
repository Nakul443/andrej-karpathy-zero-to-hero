'''
Let's do a slow, concrete dry run of this loop using tiny,
made-up probability numbers so you can see how
`prob`, `logprob`, `log_likelihood`, `nll`, and `nll / n` are computed step by step.


# How P looks
.       a       c       g       o       t
     +-------------------------------------------------
  .  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667
  a  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667
  c  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667
  g  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667
  o  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667
  t  | 0.1667  0.1667  0.1667  0.1667  0.1667  0.1667


### Setup for Our Dry Run

Suppose:
'c' -> 2 is very random and an assumption, real training would differ

* `words[:3]` = `["cat", "go"]` (two short words instead of three, so the dry run stays short and easy to track).
* `stoi` maps `"."` -> `0`, `"a"` -> `1`, `"c"` -> `2`, `"g"` -> `3`, `"o"` -> `4`, `"t"` -> `5`.
* Suppose our bigram probability table `P` has these example probabilities (`P[row_id, col_id]`):
* `P[0, 2]` (`.` -> `c`) = **`0.20`**
* `P[2, 1]` (`c` -> `a`) = **`0.50`**
* `P[1, 5]` (`a` -> `t`) = **`0.40`**
* `P[5, 0]` (`t` -> `.`) = **`0.25`**
* `P[0, 3]` (`.` -> `g`) = **`0.10`**
* `P[3, 4]` (`g` -> `o`) = **`0.50`**
* `P[4, 0]` (`o` -> `.`) = **`0.50`**



Before the loop starts:

* `log_likelihood = 0.0`
* `n = 0`

---

### Step-by-Step Dry Run

#### Word 1: `w = "cat"`

1. `chs = ["."] + list("cat") + ["."]` -> **`[".", "c", "a", "t", "."]`**
2. `zip(chs, chs[1:])` pairs each character with the next one:
* **Pair 1: `ch1 = "."`, `ch2 = "c"**`
* `ix1 = 0`, `ix2 = 2`
* `prob = P[0, 2] = 0.20`
* `logprob = ln(0.20)` approx **`-1.6094`**
* `log_likelihood` becomes `0.0 + (-1.6094)` = **`-1.6094`**
* `n` becomes **`1`**
* Prints: `.c: 0.2000 -1.6094`


* **Pair 2: `ch1 = "c"`, `ch2 = "a"**`
* `ix1 = 2`, `ix2 = 1`
* `prob = P[2, 1] = 0.50`
* `logprob = ln(0.50)` approx **`-0.6931`**
* `log_likelihood` becomes `-1.6094 + (-0.6931)` = **`-2.3025`**
* `n` becomes **`2`**
* Prints: `ca: 0.5000 -0.6931`


* **Pair 3: `ch1 = "a"`, `ch2 = "t"**`
* `ix1 = 1`, `ix2 = 5`
* `prob = P[1, 5] = 0.40`
* `logprob = ln(0.40)` approx **`-0.9163`**
* `log_likelihood` becomes `-2.3025 + (-0.9163)` = **`-3.2188`**
* `n` becomes **`3`**
* Prints: `at: 0.4000 -0.9163`


* **Pair 4: `ch1 = "t"`, `ch2 = "."**`
* `ix1 = 5`, `ix2 = 0`
* `prob = P[5, 0] = 0.25`
* `logprob = ln(0.25)` approx **`-1.3863`**
* `log_likelihood` becomes `-3.2188 + (-1.3863)` = **`-4.6051`**
* `n` becomes **`4`**
* Prints: `t.: 0.2500 -1.3863`


#### Word 2: `w = "go"`

1. `chs = ["."] + list("go") + ["."]` -> **`[".", "g", "o", "."]`**
2. Pairs in `zip(chs, chs[1:])`:
* **Pair 5: `".g"**`
* `prob = P[0, 3] = 0.10`
* `logprob = ln(0.10)` approx **`-2.3026`**
* `log_likelihood` becomes `-4.6051 + (-2.3026)` = **`-6.9077`**
* `n` becomes **`5`**
* Prints: `.g: 0.1000 -2.3026`


* **Pair 6: `"go"**`
* `prob = P[3, 4] = 0.50`
* `logprob = ln(0.50)` approx **`-0.6931`**
* `log_likelihood` becomes `-6.9077 + (-0.6931)` = **`-7.6008`**
* `n` becomes **`6`**
* Prints: `go: 0.5000 -0.6931`


* **Pair 7: `"o."**`
* `prob = P[4, 0] = 0.50`
* `logprob = ln(0.50)` approx **`-0.6931`**
* `log_likelihood` becomes `-7.6008 + (-0.6931)` = **`-8.2939`**
* `n` becomes **`7`**
* Prints: `o.: 0.5000 -0.6931`





---

### After Both Loops Finish: What Those Last 3 Lines Mean

1. **`log_likelihood = -8.2939`**
* Probabilities are between `0` and `1`, so `log(prob)` is **negative** (or `0` if `prob == 1.0`).
* Adding `logprob` is the same as **multiplying probabilities**
    in normal space (ln(p1.p2....p7)) = lnp1 + lnp2 + lnp3 + .... + lnp7
* A **higher** `log_likelihood` (closer to `0`, like `-2.0` vs `-8.3`)
    means the model assigned higher probabilities to the actual next characters.


2. **`nll = -log_likelihood = +8.2939`**
* **NLL = Negative Log-Likelihood.**
    Flipping the minus sign turns it into a positive number where **smaller is better**
    (`0` would mean perfect certainty on every character).
* Training optimizers want to **minimize** a loss value, so we flip the sign to get NLL.


3. **`nll / n = 8.2939 / 7` approx `1.1848**`
* `n` is the **total number of character transitions (bigrams) evaluated** across all words (`7` here).
* Dividing `nll` by `n` gives the **average NLL per character prediction**,
    so a longer list of words doesn't automatically make the number look bigger just because there are more pairs.

'''