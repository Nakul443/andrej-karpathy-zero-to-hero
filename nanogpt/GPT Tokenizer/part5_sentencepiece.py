"""
================================================================================
SENTENCEPIECE (LLAMA 2–STYLE BPE) STUDY SCRIPT & NOTES
================================================================================

Purpose of this file:
Move from a hand-rolled, toy BPE tokenizer to a production-style tokenizer
library (SentencePiece) configured like Llama 2, so you can see how manual
pieces (get_stats, merge, vocab IDs, byte fallback, boundary rules) work inside
a real tool.

Key takeaways:
1. You don't write BPE loops by hand in real projects:
   spm.SentencePieceTrainer.train(**options) handles pair counting, merging,
   and vocabulary building automatically.
2. Real tokenizers add guardrails around raw BPE:
   byte_fallback=True, split_digits=True, split_by_unicode_script=True, and
   add_dummy_prefix=True handle rare characters, numbers, scripts, and spaces.
3. Vocabulary layout has a specific structure:
   Special tokens (<unk>, <s>, </s>), byte tokens (<0x00>..<0xFF>), and learned
   subword/individual pieces.
4. Inspecting encode + id_to_piece shows how a trained tokenizer slices text.

--------------------------------------------------------------------------------
Q&A RECAP (FROM EARLIER IN THE STUDY SESSION)
--------------------------------------------------------------------------------
Q: What does "more steps -> larger vocab -> shorter sequence -> sweet spot" mean?
A: Each BPE merge adds 1 new token to the vocabulary and shrinks sequence length
   (more context fits in a window and attention runs faster). Too few merges
   keeps sequences long and slow; too many bloats embedding/output tables and
   creates rare, wasted tokens.

Q: Why is num_merges = vocab_size - 256?
A: Because 256 vocabulary slots are already taken by raw UTF-8 byte tokens
   (0..255). Every merge adds 1 new token starting at ID 256.

Q: Where does tokenizer "training" take place? Is merging the "training"?
A: Yes—merging is literally the training of a BPE tokenizer. There are no
   neural network weights or gradients updated; SentencePiece reads toy.txt
   locally on CPU, counts/merges pairs in C++, and writes tok400.model and
   tok400.vocab to disk.

Q: If the model doesn't know any Korean words, how does it assign them values?
A: The tokenizer doesn't "understand" Korean. With byte_fallback=True, unseen
   characters split into raw UTF-8 byte tokens (Hangul syllables are typically
   3 bytes each). Those integer IDs later index into the neural model's token
   embedding table, which only learns Korean patterns if Korean appears in the
   model's training data.

Q: What are byte tokens?
A: Vocabulary entries representing single raw UTF-8 bytes from 0 to 255
   (<0x00> through <0xFF> in SentencePiece). They act as a universal fallback
   alphabet so any text can be encoded and decoded losslessly without <unk>.
"""

import os
import sentencepiece as spm

# ------------------------------------------------------------------------------
# 1. Create a tiny sample corpus (toy.txt)
# ------------------------------------------------------------------------------
with open("toy.txt", "w", encoding="utf-8") as f:
    f.write(
        "SentencePiece is an unsupervised text tokenizer and detokenizer mainly "
        "for Neural Network-based text generation systems where the vocabulary "
        "size is predetermined prior to the neural model training."
    )

# ------------------------------------------------------------------------------
# 2. Configure SentencePiece with (best-effort) Llama 2–style BPE options
# ------------------------------------------------------------------------------
# Note: SentencePiece converts whitespace to the underscore-like marker '▁'
# (U+2581) and prepends one at the start when add_dummy_prefix=True.
options = {
    # input spec
    "input": "toy.txt",                    # reads toy.txt
    "input_format": "text",
    # output spec
    "model_prefix": "tok400",              # output filename prefix (.model / .vocab)
    # algorithm spec (BPE)
    "model_type": "bpe",
    "vocab_size": 400,
    # normalization
    "normalization_rule_name": "identity", # turn off normalization
    "remove_extra_whitespaces": False,
    "input_sentence_size": 200000000,      # max number of training sentences
    "max_sentence_length": 4192,           # max number of bytes per sentence
    "seed_sentencepiece_size": 1000000,
    "shuffle_input_sentence": True,
    # rare word treatment
    "character_coverage": 0.99995,
    "byte_fallback": True,                 # unseen chars -> UTF-8 byte tokens
    # merge rules
    "split_digits": True,
    "split_by_unicode_script": True,
    "split_by_whitespace": True,
    "split_by_number": True,
    "max_sentencepiece_length": 16,
    "add_dummy_prefix": True,
    "allow_whitespace_only_pieces": True,
    # special tokens
    "unk_id": 0,                           # UNK token MUST exist
    "bos_id": 1,                           # optional (-1 to turn off)
    "eos_id": 2,                           # optional (-1 to turn off)
    "pad_id": -1,                          # disabled
}

# ------------------------------------------------------------------------------
# 3. Train the tokenizer locally and load it back
# ------------------------------------------------------------------------------
spm.SentencePieceTrainer.train(**options)

sp = spm.SentencePieceProcessor()
sp.load("tok400.model")

# SentencePiece ID layout (with byte_fallback=True):
#   1. Special tokens (<unk>, <s>, </s>, ...)
#   2. Byte tokens (<0x00> through <0xFF>)
#   3. Learned / merged pieces and individual symbols from training
vocab = [[sp.id_to_piece(idx), idx] for idx in range(sp.get_piece_size())]
print(vocab)

# ------------------------------------------------------------------------------
# 4. Test encoding on ASCII + unseen Korean text
# ------------------------------------------------------------------------------
ids = sp.encode("hello 안녕하세요")
print(ids)
print([sp.id_to_piece(idx) for idx in ids])

# What if byte_fallback=True is removed?
# -> Byte tokens (<0x00>..<0xFF>) are not added to the vocabulary.
# -> Known pieces / spaces still encode normally, but unseen characters
#    (like Korean here) collapse to <unk> instead of falling back to bytes.