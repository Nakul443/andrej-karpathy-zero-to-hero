from part1_byte_pair_encoding_algo import get_stats, merge

# --------------------------------------------------------------------------------------------------------------------
# Setup from Part 1: BPE training to obtain 'merges' and 'ids'
# --------------------------------------------------------------------------------------------------------------------
text = (
    "Unicode! ᴜɴɪᴄᴏᴅᴇ? U̲N̲I̲C̲O̲D̲E̲! 🥺 The very name strikes fear and awe into the hearts of programmers worldwide. "
    'We all know we ought to "support Unicode" in our software (whatever that means—like using wchar_t for all the strings, right?). '
    "But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, "
    "and notes can be more than a little intimidating. I don't blame programmers for still finding the whole thing mysterious, "
    "even 30 years after Unicode's inception."
)

tokens = list(map(int, text.encode("utf-8")))

vocab_size = 276
num_merges = vocab_size - 256
ids = list(tokens)

merges = {}
for i in range(num_merges):
    stats = get_stats(ids)
    pair = max(stats, key=lambda p: stats[p])
    idx = 256 + i
    ids = merge(ids, pair, idx)
    merges[pair] = idx


# --------------------------------------------------------------------------------------------------------------------
#
# --------------------------------------------------------------------------------------------------------------------

# pair = min(stats, key=lambda p: merges.get(p, float("inf")))
"""
Picks the adjacent pair p present in tokens that has the smallest merge index (idx)
in merges (meaning BPE learned that merge rule first during training).

If a pair p isn't in merges, merges.get(p, float("inf")) gives infinity, so known merges always beat unknown pairs.
"""

# example with numbers
"""
Concrete Example With Numbers
    Suppose merges has two learned rules:
        (97, 98) -> 256 (learned first, index 256)
        (256, 99) -> (learned second, index 257

    And we call encode("abc"):
        Start: text.encode("utf-8") gives [97, 98, 99].
        Pass 1: Adjacent pairs are (97, 98) and (98, 99).
            merges.get((97, 98)) = 256; merges.get((98, 99)) = inf.
            Smallest is (97, 98) -> idx = 256.
            merge([97, 98, 99], (97, 98), 256) produces [256, 99].
        Pass 2: Adjacent pair is (256, 99).
            merges.get((256, 99)) = 257 (not inf), so pair not in merges is False.
            merge([256, 99], (256, 99), 257) produces [257].
        Pass 3: stats is empty ({}), min is not in merges -> break.
        Output: Returns [257].
"""

# why len(tokens) at least 2
"""
print(encode("h"))
"""


def encode(text):
    # given a string, return list of integers (the tokens)
    tokens = list(
        text.encode("utf-8")
    )  # Converts the input string into UTF-8 bytes and turns those bytes into a Python list of integers
    while len(tokens) >= 2:
        stats = get_stats(
            tokens
        )  # to form even one adjacent pair (tokens[i], tokens[i+1]), you need at least 2 items in tokens
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break  # nothing else can be merged

        idx = merges[pair]
        tokens = merge(tokens, pair, idx)
    return tokens


print(encode("hello world!"))
