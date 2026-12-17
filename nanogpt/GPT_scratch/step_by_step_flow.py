# --------------------------------------------------------------------------------------------------------------------
# 1. Global Dimensions: Batch Size (B) vs. Block Size (T)
# --------------------------------------------------------------------------------------------------------------------

# block size - Yes—block_size is the maximum number of characters (tokens) in one single chunk (T can be up to block_size).
# batch_size is how many separate chunks we process at the exact same time in one step (B).

# --------------------------------------------------------------------------------------------------------------------
# 2. Complete Forward Pass Pipeline Flow (What Happens After What)
# --------------------------------------------------------------------------------------------------------------------

'''
    When you call logits, loss = m(xb, yb):
        1. get_batch / xb, yb:
            - xb has shape (B, T) (integer token IDs);
            - yb has shape (B, T) (the next token ID at each spot).
        2. Token + Position Embeddings:
            - tok_emb looks up each token ID in token_embedding_table -> (B, T, n_embd).
            - pos_emb looks up 0..T-1 in position_embedding_table -> (T, n_embd).
            - x = tok_emb + pos_emb -> (B, T, n_embd).
        3. self.blocks(x) (3 Blocks in sequence):
            - Each Block does x = x + self.sa(x) (multi-head causal self-attention + projection, added to x),
                then x = x + self.ffwd(x) (expand by 4x, ReLU, shrink back, added to x).
            - Shape stays (B, T, n_embd) entering and leaving every Block.
        4. logits = self.lm_head(x):
            - Converts each token's n_embd vector into vocab_size raw scores -> (B, T, vocab_size).
        5. Loss (when targets is given):
            - Flattens logits to (B*T, vocab_size) and targets to (B*T,),
                then computes average cross-entropy loss (loss).
'''

# --------------------------------------------------------------------------------------------------------------------
# 3. Concrete Example with Small Numbers (B=1, T=2, n_embd=4, vocab_size=5)
# --------------------------------------------------------------------------------------------------------------------

# so token embedding table stores some number of embeddings for each token
# And token represents a single character in a chunk

'''
Let's use small numbers so you can track every shape and value:
    B = 1 sequence,
    T = 2 tokens (t = 0 and t = 1)
    n_embd = 4 (4 channels per token)
    n_head = 2 -> each Head has head_size = 4 // 2 = 2
    vocab_size = 5
    
Step 1: Embeddings (x = tok_emb + pos_emb)
    Suppose idx = [[2, 4]] (shape (1, 2)): # B = 1 sequence, T = 2 tokens

        tok_emb gives row 2 and row 4 from token table, say:
            t = 0: [1.0, 0.0, 2.0, 1.0]
            t = 1: [0.0, 1.0, 1.0, 0.0]
        pos_emb gives row 0 and row 1 from position table, say:
            t = 0: [0.0, 1.0, 0.0, 0.0]
            t = 1: [1.0, 0.0, 0.0, 1.0]
        Add them together (x, shape (1, 2, 4)):
            t = 0: [1.0, 1.0, 2.0, 1.0]
            t = 1: [1.0, 1.0, 1.0, 1.0]

#-----------------------------------------------------------------------------------------------------------------

        self.token_embedding_table is a lookup table with one row per token ID (0, 1, 2, 3, 4, ...)
        When you pass idx into self.token_embedding_table(idx):
            The 1st token ID in idx is 2 -> PyTorch grabs row 2 from token_embedding_table.
            The 2nd token ID in idx is 4 -> PyTorch grabs row 4 from token_embedding_table.
            (If idx had been [[7, 1]] instead, it would grab row 7 and row 1.)
        # so token embedding table stores some number of embeddings for each token
        # And token represents a single character in a chunk


        pos_emb does not look at the token IDs (2 and 4).
        It looks at the slot positions inside the sequence of length T = 2:
            torch.arange(T, device=device) # for T = 2, this creates: tensor([0, 1])
        

        self.position_embedding_table is a lookup table with one row per slot position (0, 1, 2, ... up to block_size - 1).
        When you pass torch.arange(T) into self.position_embedding_table(...):
            Slot 0 (the 1st character in the chunk) -> PyTorch grabs row 0 from position_embedding_table.
            Slot 1 (the 2nd character in the chunk) -> PyTorch grabs row 1 from position_embedding_table.


#------------------------------------------------------------------------------------------------------------------------------
'''

# --------------------------------------------------------------------------------------------------------------------
# 4. Multi-Head Self-Attention Walkthrough (Q, K, V Projections) & FeedForward
# --------------------------------------------------------------------------------------------------------------------

'''
Step 2: Inside One Block -> x = x + self.sa(x)
    self.sa has 2 heads, each with head_size = 2:
        Head 0 takes (1, 2, 4) -> outputs (1, 2, 2).
            Suppose for t = 1 it produces [0.5, -0.5].
        Head 1 takes (1, 2, 4) -> outputs (1, 2, 2).
            Suppose for t = 1 it produces [0.0, 1.0].torch.cat(..., dim=-1) glues them side-by-side into (1, 2, 4):
            t = 1 becomes [0.5, -0.5, 0.0, 1.0].
        self.proj(...) maps (1, 2, 4) -> (1, 2, 4).
            Suppose for t = 1 it outputs [0.2, 0.4, -0.2, 0.0].
    Residual add (x = x + self.sa(x)):
        At t = 1:
            [1.0, 1.0, 1.0, 1.0] + [0.2, 0.4, -0.2, 0.0] = [1.2, 1.4, 0.8, 1.0].
Step 3: Inside the Same Block -> x = x + self.ffwd(x)
Take t = 1's current vector [1.2, 1.4, 0.8, 1.0] (length 4):
    - nn.Linear(4, 16) turns those 4 numbers into 16 numbers.
    - nn.ReLU() turns any negative numbers among those 16 into 0.0 (positives stay as they are).
    - nn.Linear(16, 4) turns those 16 numbers back into a 4-number update, say [0.1, -0.1, 0.2, 0.0].
    - Residual add (x = x + self.ffwd(x)):
        At t = 1: [1.2, 1.4, 0.8, 1.0] + [0.1, -0.1, 0.2, 0.0] = [1.3, 1.3, 1.0, 1.0].
Step 4: Repeat Across All 3 Blocks, Then lm_head
    After Block 1, Block 2, and Block 3, x still has shape (1, 2, 4),
        now enriched by three cycles of attention + feed-forward updates.
    self.lm_head = nn.Linear(4, 5) turns each token's 4 numbers into 5 raw scores (logits of shape (1, 2, 5)),
        which are then compared against yb using F.cross_entropy to compute loss.
'''