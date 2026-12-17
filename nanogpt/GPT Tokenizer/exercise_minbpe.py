"""
https://github.com/karpathy/minbpe/blob/master/exercise.md
"""

from typing import Literal

import regex as re

# -----------------------------------------------------------------------------
# Helper functions for BPE
# -----------------------------------------------------------------------------


def get_stats(ids, counts=None):
    """
    Given a list of integers, return a dictionary of counts of consecutive pairs.
    Optionally allows updating an existing counts dictionary.
    """
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """
    In the list of integers (ids), replace all consecutive occurrences of pair with the new token idx.
    """
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


# -----------------------------------------------------------------------------
# Step 1: BasicTokenizer
# -----------------------------------------------------------------------------


class BasicTokenizer:
    """
    Basic Byte-Pair Encoding (BPE) Tokenizer.
    Translates between strings and sequences of integer token IDs using learned byte-pair merges.
    """

    def __init__(self):
        # merges: dict of (p0, p1) -> idx
        self.merges = {}
        # vocab: dict of idx -> bytes
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

    def train(self, text, vocab_size, verbose=False):
        """
        Train the tokenizer on input text up to the specified vocabulary size.
        vocab_size must be >= 256.
        """
        assert vocab_size >= 256, f"vocab_size must be at least 256, got {vocab_size}"
        num_merges = vocab_size - 256

        # Convert text to raw UTF-8 bytes as integers in range 0..255
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)

        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            # Find the pair with highest frequency
            pair = max(stats, key=lambda p: stats[p])
            idx = 256 + i
            # Merge all occurrences of pair with the new token idx
            ids = merge(ids, pair, idx)
            # Record the merge rule and update vocabulary
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r}) had {stats[pair]} occurrences"
                )

        self.merges = merges
        self.vocab = vocab

    def decode(self, ids):
        """
        Given a list of integer token IDs, return the decoded string.
        """
        part_bytes = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            else:
                raise ValueError(f"invalid token id: {idx}")
        text_bytes = b"".join(part_bytes)
        # Using 'replace' for any invalid byte sequences in reconstruction
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def encode(self, text):
        """
        Given a string, return the list of integer token IDs.
        """
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            # Pick the adjacent pair present in ids that was learned earliest
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # Nothing else can be merged
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids


# -----------------------------------------------------------------------------
# Step 2: RegexTokenizer
# -----------------------------------------------------------------------------

# GPT-4 split pattern from Karpathy's minbpe / OpenAI tiktoken
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


class RegexTokenizer:
    """
    Regex-based Byte-Pair Encoding (BPE) Tokenizer.
    Splits text using a regex pattern first so tokens never merge across syntactic
    categories (letters, numbers, punctuation, spaces), then trains and encodes
    each chunk independently before concatenating.
    """

    def __init__(self, pattern=None):
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.special_tokens = {}
        self.inverse_special_tokens = {}

    def register_special_tokens(self, special_tokens):
        """
        Register a dictionary of special tokens: str -> int.
        e.g. {"<|endoftext|>": 100257}
        """
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}

    def train(self, text, vocab_size, verbose=False):
        """
        Train the tokenizer on input text up to the specified vocabulary size.
        Splits text by regex pattern into chunks, and gathers pair frequencies across all chunks.
        """
        assert vocab_size >= 256, f"vocab_size must be at least 256, got {vocab_size}"
        num_merges = vocab_size - 256

        # Split text into chunks using the regex pattern
        text_chunks = re.findall(self.compiled_pattern, text)
        # Convert each chunk to a list of UTF-8 byte integers
        ids = [list(chunk.encode("utf-8")) for chunk in text_chunks]

        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            # Accumulate pair stats across all chunks
            stats = {}
            for chunk_ids in ids:
                get_stats(chunk_ids, stats)
            if not stats:
                break
            # Pick the pair with highest overall frequency
            pair = max(stats, key=lambda p: stats[p])
            idx = 256 + i
            # Merge this pair in every chunk
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            # Record merge rule and vocabulary entry
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r}) had {stats[pair]} occurrences"
                )

        self.merges = merges
        self.vocab = vocab

    def decode(self, ids):
        """
        Given a list of integer token IDs, return the decoded string.
        Handles both ordinary tokens and registered special tokens.
        """
        part_bytes = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        text_bytes = b"".join(part_bytes)
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def _encode_chunk(self, chunk_bytes):
        """
        Encode a single sequence of bytes into token IDs using learned merges.
        """
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids

    def encode_ordinary(self, text):
        """
        Encode text into token IDs without handling special tokens (ordinary text encoding).
        """
        text_chunks = re.findall(self.compiled_pattern, text)
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            chunk_ids = self._encode_chunk(chunk_bytes)
            ids.extend(chunk_ids)
        return ids

    def encode(
        self,
        text,
        allowed_special: Literal["all", "none", "none_raise"]
        | set[str]
        | list[str]
        | tuple[str, ...] = "none_raise",
    ):
        """
        Encode text to token IDs with support for special tokens.
        allowed_special can be:
          - "all": allow all registered special tokens
          - "none": treat all special tokens as ordinary text
          - "none_raise": default; raise ValueError if any special token is present in text
          - set of str: allow only the specified special tokens; others present raise ValueError
        """
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            for token in self.special_tokens:
                if token in text:
                    raise ValueError(
                        f"Encountered text corresponding to disallowed special token {token!r}. "
                        f"Pass allowed_special='all' or allowed_special={{{token!r}}} to allow it."
                    )
        elif isinstance(allowed_special, (set, list, tuple)):
            allowed_set = set(allowed_special)
            for token in self.special_tokens:
                if token in text and token not in allowed_set:
                    raise ValueError(
                        f"Encountered text corresponding to disallowed special token {token!r}."
                    )
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_set}
        else:
            raise ValueError(f"allowed_special={allowed_special!r} not understood")

        if not special:
            return self.encode_ordinary(text)

        # Split text on allowed special tokens
        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        special_chunks = re.split(special_pattern, text)
        ids = []
        for part in special_chunks:
            if part in special:
                ids.append(special[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids


# -----------------------------------------------------------------------------
# Step 3: GPT4Tokenizer (matching OpenAI cl100k_base / tiktoken)
# -----------------------------------------------------------------------------


def bpe(mergeable_ranks, token, max_rank):
    """
    Helper function to recover the BPE merge tree for a given token.
    Splits the token into individual bytes and simulates greedy BPE merges
    according to mergeable_ranks, stopping before reaching max_rank.
    """
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        assert min_idx is not None
        parts = (
            parts[:min_idx]
            + [parts[min_idx] + parts[min_idx + 1]]
            + parts[min_idx + 2 :]
        )
    return parts


def recover_merges(mergeable_ranks):
    """
    Given the mergeable_ranks dict from tiktoken (token_bytes -> rank),
    recover the exact pairs (p0_rank, p1_rank) -> merged_rank.
    """
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2, f"Expected pair of length 2, got {len(pair)}"
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank
    return merges


class GPT4Tokenizer(RegexTokenizer):
    """
    GPT-4 (cl100k_base) Tokenizer.
    Reconstructs the 100,000 merge rules from tiktoken's cl100k_base mergeable_ranks,
    accounts for byte shuffling in the first 256 ranks, and supports special tokens.
    Produces identical results to tiktoken.
    """

    def __init__(self):
        super().__init__(pattern=GPT4_SPLIT_PATTERN)
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        mergeable_ranks = enc._mergeable_ranks

        # 1. Recover raw merges: (p0, p1) -> idx
        self.merges = recover_merges(mergeable_ranks)

        # 2. Build vocabulary: idx -> bytes
        self.vocab = {rank: token for token, rank in mergeable_ranks.items()}

        # 3. GPT-4 permutes its raw bytes: rank 0..255 are not bytes 0..255
        self.byte_shuffle = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: i for i, v in self.byte_shuffle.items()}

        # 4. Register special tokens from tiktoken cl100k_base
        self.register_special_tokens(enc._special_tokens)

    def _encode_chunk(self, chunk_bytes):
        """
        Encode a sequence of bytes using the shuffled byte IDs and learned merges.
        """
        # Map raw bytes through byte_shuffle to get starting token IDs
        ids = [self.byte_shuffle[b] for b in chunk_bytes]
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids


if __name__ == "__main__":
    from pathlib import Path

    print("=== Step 1: Testing BasicTokenizer ===")

    # Load sample text (Shakespeare from nanogpt)
    sample_path = Path(__file__).resolve().parent.parent / "GPT_scratch" / "input.txt"
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            text = f.read()[:5000]  # First 5000 characters for quick training
    else:
        text = "Hello world! This is a simple test for the byte pair encoding tokenizer. Hello world again!"

    tokenizer = BasicTokenizer()
    target_vocab_size = 280  # 24 merges
    print(
        f"Training on {len(text)} characters with target vocab_size={target_vocab_size}..."
    )
    tokenizer.train(text, vocab_size=target_vocab_size, verbose=True)

    test_text = "First Citizen:\nBefore we proceed any further, hear me speak."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    print("\n--- Test Encode & Decode ---")
    print(f"Original text: {test_text!r}")
    print(
        f"Encoded tokens ({len(encoded)} tokens, raw bytes were {len(test_text.encode('utf-8'))}): {encoded}"
    )
    print(f"Decoded text: {decoded!r}")

    assert decoded == test_text, "Decoded text does not match original!"
    print(
        "\nRound-trip assertion passed! encode() -> decode() reconstructed the original text perfectly."
    )

    print("\n" + "=" * 50)
    print("=== Step 2: Testing RegexTokenizer ===")
    print("=" * 50)

    regex_tok = RegexTokenizer()
    print(
        f"Training RegexTokenizer on {len(text)} characters with target vocab_size={target_vocab_size}..."
    )
    regex_tok.train(text, vocab_size=target_vocab_size, verbose=True)

    regex_encoded = regex_tok.encode(test_text)
    regex_decoded = regex_tok.decode(regex_encoded)

    print("\n--- Test RegexTokenizer Encode & Decode ---")
    print(f"Original text: {test_text!r}")
    print(f"Encoded tokens ({len(regex_encoded)} tokens): {regex_encoded}")
    print(f"Decoded text: {regex_decoded!r}")
    assert regex_decoded == test_text, (
        "RegexTokenizer decoded text does not match original!"
    )
    print("\nRound-trip assertion passed for RegexTokenizer!")

    print("\n--- Comparison: BasicTokenizer vs RegexTokenizer Merged Tokens ---")
    print("BasicTokenizer merges that cross word/space boundaries:")
    cross_category_basic = [
        (idx, regex_tok.vocab.get(idx, b""), tokenizer.vocab[idx])
        for idx in range(256, target_vocab_size)
        if b" " in tokenizer.vocab[idx] and tokenizer.vocab[idx] != b"  "
    ]
    for idx, _, basic_b in cross_category_basic[:5]:
        print(f"  token {idx}: {basic_b!r}")

    print(
        "\nRegexTokenizer merges (notice tokens NEVER merge letter + trailing space or punctuation + newline):"
    )
    for idx in range(256, 256 + 10):
        print(f"  token {idx}: {regex_tok.vocab[idx]!r}")

    print("\n" + "=" * 50)
    print("=== Step 3: Testing GPT4Tokenizer against tiktoken ===")
    print("=" * 50)

    import tiktoken

    print("Loading GPT4Tokenizer (reconstructing 100k merges from cl100k_base)...")
    gpt4_tok = GPT4Tokenizer()
    enc = tiktoken.get_encoding("cl100k_base")
    print("Loaded successfully!")

    test_strings = [
        "hello world!!!? (안녕하세요!) lol123 😉",
        "First Citizen:\nBefore we proceed any further, hear me speak.",
        "The quick brown fox jumps over the lazy dog. 1234567890",
        "   multiple    spaces   and\r\n\tnewlines\n",
        "Python 3.12 + PyTorch = 🚀🔥",
    ]

    for test_s in test_strings:
        print(f"\nTesting: {test_s!r}")
        our_ids = gpt4_tok.encode(test_s)
        tik_ids = enc.encode(test_s)
        print(f"  GPT4Tokenizer tokens: {our_ids}")
        print(f"  tiktoken tokens:      {tik_ids}")
        assert our_ids == tik_ids, f"Mismatch in encoding for {test_s!r}"
        decoded_s = gpt4_tok.decode(our_ids)
        assert decoded_s == test_s, f"Mismatch in decoding for {test_s!r}"
        print("  Tokens match tiktoken exactly! decode() perfectly matched!")

    print("\nAll Step 3 tests passed! GPT4Tokenizer matches tiktoken identically.")

    print("\n" + "=" * 50)
    print("=== Step 4: Testing Special Tokens Handling ===")
    print("=" * 50)

    # 1. allowed_special='all'
    special_test_strings = [
        "<|endoftext|>hello world",
        "hello <|fim_prefix|>world<|fim_suffix|>! <|fim_middle|>",
        "<|endoftext|><|endofprompt|>",
        "special: <|endoftext|> inside text <|endofprompt|>",
    ]

    for s in special_test_strings:
        our_ids = gpt4_tok.encode(s, allowed_special="all")
        tik_ids = enc.encode(s, allowed_special="all")
        print(f"\nTesting allowed_special='all' for {s!r}:")
        print(f"  our tokens:      {our_ids}")
        print(f"  tiktoken tokens: {tik_ids}")
        assert our_ids == tik_ids, f"Mismatch with tiktoken for {s!r}"
        decoded = gpt4_tok.decode(our_ids)
        assert decoded == s, f"Mismatch decoding special tokens for {s!r}"
        print("  Tokens and decoding match tiktoken exactly!")

    # 2. allowed_special as a set (e.g. only {'<|endoftext|>'})
    s = "<|endoftext|>hello world"
    our_ids = gpt4_tok.encode(s, allowed_special={"<|endoftext|>"})
    tik_ids = enc.encode(s, allowed_special={"<|endoftext|>"})
    assert our_ids == tik_ids
    print(f"\nAllowed special set test passed: {our_ids}")

    # 3. Disallowed special token raises ValueError
    print("\nTesting disallowed special token raises ValueError...")
    try:
        gpt4_tok.encode(
            "<|endoftext|>hello world"
        )  # default allowed_special='none_raise'
        raise AssertionError(
            "Should have raised ValueError on disallowed special token!"
        )
    except ValueError as e:
        print(f"  Successfully caught expected error: {e}")

    try:
        gpt4_tok.encode("hello <|fim_prefix|>", allowed_special={"<|endoftext|>"})
        raise AssertionError(
            "Should have raised ValueError on disallowed <|fim_prefix|>!"
        )
    except ValueError as e:
        print(f"  Successfully caught expected error: {e}")

    # 4. allowed_special='none' treats special tokens as ordinary text
    print("\nTesting allowed_special='none' (treats special tokens as plain text)...")
    s = "<|endoftext|>hello world"
    our_ids = gpt4_tok.encode(s, allowed_special="none")
    tik_ids = enc.encode(s, allowed_special=set(), disallowed_special=())
    print(f"  our tokens:      {our_ids}")
    print(f"  tiktoken tokens: {tik_ids}")
    assert our_ids == tik_ids
    assert gpt4_tok.decode(our_ids) == s
    print("  Matches tiktoken plain-text encoding identically!")

    print("\nAll Step 4 tests passed! Special tokens fully supported.")
