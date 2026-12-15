# 1. using utf-8

# 2. we don't want to use the raw bytes of the utf-8 encoding


# 3. the savior: byte-pair encoding algorithm
text = (
    "Unicode! ᴜɴɪᴄᴏᴅᴇ? U̲N̲I̲C̲O̲D̲E̲! 🥺 The very name strikes fear and awe into the hearts of programmers worldwide. "
    "We all know we ought to \"support Unicode\" in our software (whatever that means—like using wchar_t for all the strings, right?). "
    "But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, "
    "and notes can be more than a little intimidating. I don't blame programmers for still finding the whole thing mysterious, "
    "even 30 years after Unicode's inception."
)
tokens = text.encode("utf-8") # raw bytes
tokens = list(map(int, tokens)) # convert to a list of integers in range 0..255 (just for convenience)
# print('---')
# print(text)
# print("length:", len(text))
# print('---')
# print(tokens)
# print("length:", len(tokens))


# 4. find the pair of tokens that occur most frequently
def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]): # pythonic way to iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1
    return counts

stats = get_stats(tokens)
# print(stats)
# print(sorted(((v,k) for k,v in stats.items()), reverse=True))


# 5. now we will iterate over the sequence and create a new token
    # with the ID of 256 (cuz rest tokens are from 0 to 255)
    # and everytime we see (101,32) (which is the most common, use print to understand)
    # and replace it with 256

top_pair = max(stats, key=lambda pair: stats[pair])
print(top_pair)

def merge(ids, pair, idx):
    # in the list of ints (ids), replace all consecutive occurence of pair with the new token idx
    newids = []
    i = 0
    while i < len(ids):
        # if we are not at the very last position and the pair matches, replace it
        # implemented last position check cuz i+1 will go out of bounds
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

# small example:
# list given: [5,6,6,7,9,1]
# we want to replace (6,7) with 99
# print(merge([5,6,6,7,9,1], (6,7), 99))

tokens2 = merge(tokens, top_pair, 256)
# print(tokens2)
# print("length:", len(tokens2))
# you will notice a decrease in the overall length


# 6. now we'll just do it again
# find the most common pair and replace it

# -------------------------------------------------------------------------------------------------------------------
# 7. while loop
# -------------------------------------------------------------------------------------------------------------------
'''
the more steps we take
larger will be our vocabulary
the shorter will be our sequence
in practice find the sweet spot 
'''


# -------------------------------------------------------------------------------------------------------------------
# 8.
# a little detour before the while loop
# adding a bigger "text"
# -------------------------------------------------------------------------------------------------------------------

# ---
vocab_size = 276 # the desired final vocabulary size
num_merges = vocab_size - 256
ids = list(tokens) # copy so we don't destroy the original list

merges = {} # (int, int) -> int
for i in range(num_merges):
    stats = get_stats(ids)
    pair = max(stats, key=lambda p: stats[p]) # type-safe replacement for stats.get
    idx = 256 + i # assigning the 256th position to the new token of the combined pair
    # print(f"merging {pair} into a new token {idx}")
    ids = merge(ids, pair, idx)
    merges[pair] = idx


# -------------------------------------------------------------------------------------------------------------------
# 9. compression ratio
# -------------------------------------------------------------------------------------------------------------------
# print("token length:", len(tokens))
# print("ids length:", len(ids))
# print(f"compression ratio: {len(tokens) / len(ids):.2f}X")


# -------------------------------------------------------------------------------------------------------------------
# 10. 
# -------------------------------------------------------------------------------------------------------------------