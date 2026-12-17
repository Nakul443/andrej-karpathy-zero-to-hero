import regex as re

# --------------------------------------------------------------------------------------------------------------------
# 1. GPT-2 Regex Pattern Compilation (gpt2pat)
# --------------------------------------------------------------------------------------------------------------------

gpt2pat = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


# --------------------------------------------------------------------------------------------------------------------
# 2. Text Splitting via Regex (re.findall)
# --------------------------------------------------------------------------------------------------------------------

print(re.findall(gpt2pat, "Hello world how are you"))
# what does re.findall do
# see the tokenizer.png diagram as reference
"""
it takes the gpt2pat pattern and tries to match it against the "Hello world" string
matching is done as you go left to right

the result will give us ['hello', 'world', 'how', 'are', 'you']
and all these 5 strings will independently go from text to a token sequence
and the token sequence will be concatenated
"""


# --------------------------------------------------------------------------------------------------------------------
# 3. Unicode Categories in Regex: \p{L} and \p{N}
# --------------------------------------------------------------------------------------------------------------------

r"""
\p{L}
\p{N}

read about them, something to do with regex and shit
"""
