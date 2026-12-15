#----------------------------------------------------------------------------------
# the tokenizer is a whole different component from the LLM
#----------------------------------------------------------------------------------

'''
it has its own dataset, training set and we'll use the byte pair algorithm to train this tokenizer
this is a completely separate pre-processing stage
once you have the trained tokenizer, the vocabulary,
and you have the merges
we can do both encoding and decoding

tokenizer is the translation layer between raw text
and turn it into a token sequence
and vice versa
'''

'''
the LLM is trained as a step two after all this process
typically all the training data of the language model is passed
through the tokenizer first and translate everything into tokens
and then the LLM can read it all

'''