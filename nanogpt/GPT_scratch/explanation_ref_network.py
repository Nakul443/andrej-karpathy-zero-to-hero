'''
what we have implemented here is just the decoder part
there is no cross attention
only self attention (blabbering on according to a given data set)

the fact that we used a triangular mask to mask out the attention
makes it a decoder




so what the paper did was use a language like french
and decode that to english


the encoder would read the french
and we'll create tokens from that french just like we did in our version from shakespeare's work
and we'll put a transformer on the french tokens but there will be no triangular mask
and all the tokens will be allowed to talk to each other as much as they want
and they're just encoding whatever the content of this french
once it is encoded, they are feeded into the decoder through cross attention
'''