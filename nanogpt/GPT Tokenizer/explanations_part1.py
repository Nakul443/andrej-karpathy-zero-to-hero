# 1. using utf-8
'''
we will be using utf-8 and not utf-16 or utf-32
cuz the rest two waste a lot of space in encoding
# print(list("안녕하세요 👋 (hello in Korean!)".encode("utf-8")))
# print(list("안녕하세요 👋 (hello in Korean!)".encode("utf-16")))
# print(list("안녕하세요 👋 (hello in Korean!)".encode("utf-32")))

and we have limited context length
'''

#----------------------------------------------------------------------------------
# we don't want to use the raw bytes of the utf-8 encoding
#----------------------------------------------------------------------------------
'''
we want to support larger vocabulary size that we can tune as a hyper parameter
but we want to stick with the utf-8 encoding
'''

#----------------------------------------------------------------------------------
# the savior: byte-pair encoding algorithm
#----------------------------------------------------------------------------------
'''
this will allow us to compress these sequences to a variable amount

find the pair of tokens that occur the most frequently
once we identify that pair
we replace that pair with just a single new token
that we append to our vocabulary

Suppose the data to be encoded is


aabdaaabac
The byte pair "aa" occurs most often,
so it will be replaced by a byte that is not used in the data,
such as "Z". Now there is the following data and replacement table:


ZabdZabac
Z=aa
Then the process is repeated with byte pair "ab", replacing it with "Y":

ZYdZYac
Y=ab
Z=aa
The only literal byte pair left occurs only once,
and the encoding might stop here.
Alternatively, the process could continue with recursive encoding, replacing "ZY" with "X":

(Cut off at the bottom, which would yield: XdXac with X=ZY)

This data cannot be compressed further by byte pair encoding
cuz there are no pairs of bytes that occur more than once
'''


