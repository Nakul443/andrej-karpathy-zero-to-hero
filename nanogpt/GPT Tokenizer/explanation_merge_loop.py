'''
Suppose our text is `"ababac"`,
which encodes to UTF-8 byte integers:

* `'a'` = `97`, `'b'` = `98`, `'c'` = `99`
* `ids = [97, 98, 97, 98, 97, 99]` (length `6`)

------------------------------------------------------------------

### Step 1: `get_stats(ids)` — Counting Adjacent Pairs

`zip(ids, ids[1:])` pairs up neighboring elements:

* `(97, 98)` at index `0..1`
* `(98, 97)` at index `1..2`
* `(97, 98)` at index `2..3`
* `(98, 97)` at index `3..4`
* `(97, 99)` at index `4..5`

Counts dictionary (`stats`):

* `(97, 98)`: `2`
* `(98, 97)`: `2`
* `(97, 99)`: `1`

`max(stats, key=lambda p: stats[p])` picks `(97, 98)`
(a tie with `(98, 97)` at count `2`, and `(97, 98)` appeared first).

---------------------------------------------------------------------------------------------

### Step 2: `merge(ids, pair=(97, 98), idx=256)` — How the Pointer Moves

Let's trace `merge([97, 98, 97, 98, 97, 99], (97, 98), 256)` step by step:

* **`i = 0`**: `ids[0]=97`, `ids[1]=98` -> **match!**
* `newids.append(256)` -> `[256]`
* `i += 2` -> `i` jumps to **`2`** (skipping the `98` we just merged).


* **`i = 2`**: `ids[2]=97`, `ids[3]=98` -> **match!**
* `newids.append(256)` -> `[256, 256]`
* `i += 2` -> `i` jumps to **`4`**.


* **`i = 4`**: `ids[4]=97`, `ids[5]=99` -> **no match** (`99 != 98`).
* `newids.append(97)` -> `[256, 256, 97]`
* `i += 1` -> `i` moves to **`5`**.


* **`i = 5`**: `i < len(ids) - 1` (`5 < 5`) is **`False`** (we're at the last item, so `ids[i+1]` would be out of bounds).
* `newids.append(99)` -> `[256, 256, 97, 99]`
* `i += 1` -> `i` becomes `6`, loop ends.

Resulting `ids`: **`[256, 256, 97, 99]`** (length shrunk from `6` to `4`).

---

### Step 3: Next Merge Round (`i = 1`, New Token `257`)

Now `ids` is `[256, 256, 97, 99]`:

1. `get_stats(ids)` finds adjacent pairs:
* `(256, 256)`: count `1`
* `(256, 97)`: count `1`
* `(97, 99)`: count `1`


2. Suppose `(256, 256)` is picked and assigned `idx = 257`:
* `merge([256, 256, 97, 99], (256, 256), 257)` -> **`[257, 97, 99]`** (length now `3`).
* `merges[(256, 256)] = 257`.

---

### Step 4: Compression Ratio (`len(tokens) / len(ids)`)

* Original byte token length (`len(tokens)`): **`6`**
* After merges (`len(ids)`): **`3`**
* Compression ratio: `6 / 3` = **`2.00X`**
    (meaning the sequence is now half as long,
    so a fixed `block_size` context window in a transformer fits twice as much text!).

In your script with `vocab_size = 276`,
it repeats this for `num_merges = 20` steps (`idx = 256` up to `275`),
replacing the top pair each time and saving every rule in `merges`.
'''