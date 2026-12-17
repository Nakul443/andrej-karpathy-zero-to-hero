"""
Given a sequence of integers in the range [0,vocab_size], what is the text?
"""

from part1_byte_pair_encoding_algo import get_stats, merge

# --------------------------------------------------------------------------------------------------------------------
# 1. Setup from Part 1: BPE Training (merges & ids)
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
# 2. Building the Vocabulary Byte Map (vocab: Token ID -> Bytes)
# --------------------------------------------------------------------------------------------------------------------
"""
Every raw byte has an integer value from 0 to 255 (range(256)).
bytes([idx]) turns that single integer into a 1-byte object (for example, bytes([97]) is b'a', and bytes([32]) is b' ').
{idx: bytes([idx]) for idx in range(256)} creates a dictionary with 256 starting entries:

0 -> b'\x00'
...
97 -> b'a'
...
255 -> b'\xff'


For each (p0, p1) -> idx in merges.items():

vocab[p0] looks up the bytes for the first token in the pair.
vocab[p1] looks up the bytes for the second token in the pair.
vocab[p0] + vocab[p1] glues those two byte sequences together into a longer byte sequence.
vocab[idx] = ... saves that combined byte sequence under the new token ID idx.
"""
vocab = {idx: bytes([idx]) for idx in range(256)}
for (p0, p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]


# --------------------------------------------------------------------------------------------------------------------
# 3. The decode Function (Byte Join & UTF-8 Decode)
# --------------------------------------------------------------------------------------------------------------------


def decode(ids):
    # given ids (list of integers), return Python string
    tokens = b"".join(
        vocab[idx] for idx in ids
    )  # these tokens right now are just raw bytes
    text = tokens.decode(
        "utf-8", errors="replace"
    )  # we will get a string; errors="replace" handles invalid bytes gracefully
    return text


# --------------------------------------------------------------------------------------------------------------------
# 4. Round-Trip Verification & Fallback Decoding
# --------------------------------------------------------------------------------------------------------------------

print(decode([128]))
print(decode(ids))
print("Decoded matches original text?", decode(ids) == text)
