#--------------------------------------------------------------------------------------------------------
# what is a unicode code point
#--------------------------------------------------------------------------------------------------------

'''
A **Unicode code point** is simply the **unique ID number** Unicode assigns to an abstract character or symbol—like a letter, digit, punctuation mark, or emoji—before any encoding (like UTF-8 or UTF-16) turns that number into bytes.

They are usually written as **`U+`** followed by hexadecimal digits:

* `'A'` -> **`U+0041`** (decimal `65`)
* `'é'` -> **`U+00E9`** (decimal `233`)
* `'🥺'` -> **`U+1F97A`** (decimal `129402`)

---

### Code Point vs. UTF-8 Bytes (The Key Distinction)

A **code point** is the **label/number** for the character; **UTF-8** is how you pack that number into raw bytes (`0..255`) for storage or transmission:

* `'A'` is **1 code point** (`U+0041`) -> **1 byte** in UTF-8: `[0x41]` (`[65]`).
* `'🥺'` is **1 code point** (`U+1F97A`) -> **4 bytes** in UTF-8: `[0xF0, 0x9F, 0xA5, 0xBA]` (`[240, 159, 165, 186]`).

So in your BPE tokenizer:

* When you start from **Unicode code points**,
    every single `U+...` symbol is treated as its own initial token (over `130,000` of them).
* When you start from **UTF-8 bytes**,
    `'🥺'` begins as **4 separate byte tokens** (`240, 159, 165, 186`) from the `0..255` byte table,
    and BPE can merge those bytes if they appear together often enough.

'''

#--------------------------------------------------------------------------------------------------------
# How the emoji 🥺 is split into UTF-8 byte integers and how BPE handles it.
#--------------------------------------------------------------------------------------------------------
'''

The emoji **`🥺`** (`U+1F97A`) is **1 Unicode code point**, which UTF-8 encodes as **4 bytes**.

---

In UTF-8, characters above basic ASCII use multiple bytes with specific leading bit patterns:

* Hexadecimal UTF-8 bytes: `F0`, `9F`, `A5`, `BA`
* Convert each hex byte to base-10 integer
    (which is what `list("🥺".encode("utf-8"))` gives):
        * `0xF0` = `15 * 16 + 0` = **`240`**
        * `0x9F` = `9 * 16 + 15` = **`159`**
        * `0xA5` = `10 * 16 + 5` = **`165`**
        * `0xBA` = `11 * 16 + 10` = **`186`**

So in Python:

list("🥺".encode("utf-8"))  # -> [240, 159, 165, 186]


---------------------------------------------------------------------------------------------------------------

### 2. How BPE Handles `[240, 159, 165, 186]`

#### A. At the Start (Base Vocabulary `0..255`)

* Because `vocab` starts with all 256 byte values (`0..255`),
    the tokenizer **already has** `240`, `159`, `165`, and `186` as individual tokens.
* Right after `.encode("utf-8")`,
    `'🥺'` is simply four separate token IDs: **`[240, 159, 165, 186]`**.
* Even if `'🥺'` never appears often enough to form a merged token,
    `decode([240, 159, 165, 186])` joins those 4 bytes
    back into `b'\xf0\x9f\xa5\xba'` and decodes cleanly into `'🥺'`.

#### B. During Training & Encoding (Merging Byte Pairs)

If `'🥺'` shows up frequently in the training corpus,
adjacent pairs inside `[240, 159, 165, 186]` can get merged over multiple rounds
for example:

    1. `(240, 159)` -> say new ID **`256`** -> `[256, 165, 186]`
    2. `(165, 186)` -> say new ID **`257`** -> `[256, 257]`
    3. `(256, 257)` -> say new ID **`258`** -> **`[258]`** (the entire `'🥺'` compressed into a single token!)

In your `encode(text)` loop,
    those merges happen step-by-step whenever
    `min(stats, key=lambda p: merges.get(p, float("inf")))`
    finds a matching pair in `merges`,
    shrinking `[240, 159, 165, 186]`
    down as far as the learned vocabulary allows.


----------------------------------------------------------------------------------------------------------------------------------

#### C. What Happens if You `decode` Only Part of It?

Remember `decode` with `errors="replace"`:

* Decoding the **full** list `[240, 159, 165, 186]` gives `'🥺'`.
* Decoding a **cut-off slice** like `[240, 159]`
    (only 2 of the 4 bytes) gives an incomplete UTF-8 sequence, so `errors="replace"`
    turns the broken bytes into ``
    instead of crashing with `UnicodeDecodeError`.

'''

#--------------------------------------------------------------------------------------------------------
# Why plain Byte-Pair Encoding (BPE) wastes vocabulary slots
# and how adding a rule against merging across character types
# (with an exception for spaces) fixes it
#--------------------------------------------------------------------------------------------------------


'''

### 1. Why BPE Is Popular (The Middle Ground)

* **Word-level tokenizers** need a huge vocabulary and still break on unseen words or typos.
* **Character-level tokenizers** have a tiny vocabulary,
    but sequences get very long because every character is a separate token.
* **BPE** sits in the middle:
    common sequences (like whole common words or suffixes) become single tokens,
    while rare words stay split into smaller pieces.


------------------------------------------------------------------------------------------------------------

### 2. Code Points vs. Raw Bytes (`256` vs. `130,000+`)

* Traditional BPE often starts from **Unicode code points**,
    meaning the starting table needs **over 130,000 symbols**
    before even learning a single merged token
    huge compared to a typical `32,000` to `64,000` total vocabulary.


* **Byte-level BPE** starts with just **256 raw bytes** (`0..255`),
    which can represent any text without ever hitting an unknown symbol.

-------------------------------------------------------------------------------------------------------------

# Why 130,000 symbols

Because **Unicode** assigns a separate number (called a **code point**)
to characters across almost every writing system on Earth
Latin, Cyrillic, Arabic, Devanagari, CJK (Chinese, Japanese, Korean) characters,
math symbols, punctuation, and emojis.

There are **over 140,000 (130,000+ when that excerpt was written)
    defined Unicode code points** in total.
If a tokenizer starts at the code-point level
and tries to give every single possible Unicode character its own initial token ID:
    * You already burn **130,000+ vocabulary slots** on individual characters
        many of which might rarely or never appear in your training data.
    * Your total vocabulary would have to be **130,000 + however
    many merged words/subwords you want**, making embedding tables (`vocab_size x n_embd`)
    and final output layers (`n_embd x vocab_size`) much bigger and slower.

By contrast, **UTF-8** encodes any of those 130,000+ Unicode characters
    as a sequence of **1 to 4 bytes**,
    and each byte is just a number from `0` to `255`
    so starting with **256 byte tokens** covers all of Unicode
    from day one with a tiny base table.

-------------------------------------------------------------------------------------------------------------------------

### 3. The Problem With Pure Byte-Level BPE (`dog.` vs `dog!` vs `dog?`)

Because BPE merges whichever adjacent pair is **most frequent** (`max(stats, ...)`),
raw byte-level BPE can get greedy and waste token slots on messy variations:

* Suppose `"dog"` appears often, and right after it you frequently see `.`, `!`, or `?` (`dog.`, `dog!`, `dog?`).
* BPE might create separate tokens for `dog.`, `dog!`, `dog?`
    (and other punctuation/number combinations) instead of keeping `dog` clean and reusable.
* In a fixed vocabulary budget (say `32,000` tokens),
    spending slots on word-plus-punctuation pairs
    steals slots that could hold better words or subwords.

-----------------------------------------------------------------------------------------------------------------------

### 4. The Fix: Don't Merge Across Character Categories (Except Spaces)

To stop those messy cross-boundary merges:

* **Prevent merging across character categories**
    (for example, don't let letters merge directly into punctuation or digits during BPE splitting/merging).

* **Keep an exception for spaces:**
    spaces are allowed to attach/merge cleanly
    so you don't waste tokens on separate leading spaces everywhere
    boosting **compression efficiency** (shorter token sequences)
    while only slightly splitting words across tokens.

(In practice, this is the exact motivation behind **regex pre-tokenization** in GPT-2/BPE:
splitting text into chunks by category—letters, numbers, punctuation,
whitespace—before running BPE merges inside those chunks.)
'''