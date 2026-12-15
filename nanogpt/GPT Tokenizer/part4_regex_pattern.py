import regex as re

gpt2pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

print(re.findall(gpt2pat, "Hello world how are you"))
# what does re.findall do
# see the tokenizer.png diagram as reference
'''
it takes the gpt2pat pattern and tries to match it against the "Hello world" string
matching is done as you go left to right

the result will give us ['hello', 'world', 'how', 'are', 'you']
and all these 5 strings will independently go from text to a token sequence
and the token sequence will be concatenated
'''