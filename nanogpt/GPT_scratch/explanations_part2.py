
# Each Head outputs a tensor of shape (B, T, head_size)
# What does each head output
# concrete example
'''
Suppose B = 1 sequence, T = 2 tokens (t = 0 and t = 1), and head_size = 2:
    Each head outputs 2 numbers for t = 0 and 2 numbers for t = 1 -> shape (1, 2, 2).
    For example, Head 0 might output:
        At t = 0: [0.3, -0.1]
        At t = 1: [0.5, -0.5]
    Meanwhile, Head 1 (with its own key, query, and value weights) might output:
        At t = 0: [0.2, 0.4]
        At t = 1: [0.0, 1.0]

    Then MultiHeadAttention glues those outputs side-by-side along the last dimension (torch.cat(..., dim=-1)),
    turning two (1, 2, 2) tensors into one (1, 2, 4) tensor before self.proj maps it back to (1, 2, n_embd).
'''

# where do the numbers inside head come from
'''
Where Each Piece Comes From

1. Input x (shape (B, T, n_embd)):
    Comes into the head already holding each token's combined character + position vector.
2. Three weight tables inside Head:
    self.key (n_embd x head_size)
    self.query (n_embd x head_size)
    self.value (n_embd x head_size)
    (Each head has its own separate copy of these three tables.)
3. Three steps turn those into the head's output (out = wei @ v):
    Step A — Make k, q, and v:
        Multiply x by self.key, self.query, and self.value.
    Step B — Make wei (the percentages):
        Compare q against k (scaled, masked with tril so future tokens become -inf,
        then passed through softmax so each row sums to 1.0).
    Step C — Blend v using wei:
        For each token position t,
        take wei's row of weights and multiply-add the v vectors of tokens 0..t.
'''

# Concrete Example With Actual Numbers for numbers inside head
'''
Suppose we have T = 2 tokens (t = 0 and t = 1) and head_size = 2.
Suppose after multiplying x by self.value, our two value vectors (v, shape (1, 2, 2)) are:
    v at t = 0: [2.0, 4.0]
    v at t = 1: [6.0, 0.0]
And suppose after comparing q and k, masking, and applying softmax,
    our attention weights (wei, shape (1, 2, 2)) are:
        Row for t = 0: [1.0, 0.0] (100% from t = 0, 0% from t = 1)
        Row for t = 1: [0.25, 0.75] (25% from t = 0, 75% from t = 1)
Now compute out = wei @ v:
    For t = 0 (using weights [1.0, 0.0]):
        First number: (1.0 * 2.0) + (0.0 * 6.0) = 2.0 + 0.0 = 2.0
        Second number: (1.0 * 4.0) + (0.0 * 0.0) = 4.0 + 0.0 = 4.0
        Output at t = 0: [2.0, 4.0]
    For t = 1 (using weights [0.25, 0.75]):
        First number: (0.25 * 2.0) + (0.75 * 6.0) = 0.5 + 4.5 = 5.0
        Second number: (0.25 * 4.0) + (0.75 * 0.0) = 1.0 + 0.0 = 1.0
        Output at t = 1: [5.0, 1.0]

So the head outputs [[2.0, 4.0], [5.0, 1.0]] (shape (1, 2, 2)).
Every number came from multiplying wei weights by the v values
that were themselves created by multiplying x by self.value.
'''


# MultiHeadAttention
# why multiple heads?
'''
Why multiple heads? One head only looks for one type of pattern at a time
(for example, matching vowels or checking the previous character).
Multiple heads let different heads focus on different relationships at the same time.

self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]):
    Creates num_heads separate Head objects inside a PyTorch module list
    so PyTorch tracks all their parameters properly.

torch.cat([h(x) for h in self.heads], dim=-1):
    Each head outputs (B, T, head_size)
    Gluing them along dim=-1 puts their feature lists side-by-side into (B, T, num_heads * head_size).
    When num_heads = 4, n_embd = 32, and head_size = 32 // 4 = 8, 4 * 8 = 32 (n_embd).

self.proj = nn.Linear(n_embd, n_embd):
    After gluing the heads together, this linear layer mixes/projects those
    concatenated features back into the residual stream space ((B, T, n_embd)).
'''

# FeedForward
'''
Self-attention is communication — tokens look at earlier tokens and gather information.
FeedForward is computation / "thinking"
after gathering info from earlier tokens,
each token position on its own runs its vector through a small neural network to process what it just collected.

nn.Linear(n_embd, 4 * n_embd):
    Expands each token's vector from n_embd (e.g. 32) to 4 * n_embd (128),
    giving it more room to compute intermediate features.

nn.ReLU(): Non-linear activation (max(0, value)).
    Without non-linearities like ReLU,
    stacking linear layers would just collapse into a single linear transformation
    ReLU lets the network learn curved, complex rules.

Second linear layer:
    Projects back down to n_embd (32) so it matches the channel size n_embd.
'''


# Class Block
# A block has two jobs:

# Attention is communication. Each token looks at the other tokens and collects information from them.
# Feed forward is computation. Each token then thinks about what it collected, on its own.
'''
A Block packages communication (sa) followed by computation (ffwd), both wrapped in residual connections (x + ...):

def forward(self, x):
    x = x + self.sa(x)    # 1. gather info from past tokens & add onto x
    x = x + self.ffwd(x)  # 2. think about it per token & add onto x
    return x

Why x + ...?
    Remember the benefit of keeping x:
        x acts as a running baseline/highway so information isn't wiped out
        and gradients have a clean path backward during training.
'''


# self.blocks in BigramLanguageModel
'''
Instead of a single attention step, stacking multiple Blocks
(nn.Sequential(Block(...), Block(...), Block(...)))
lets the model do multiple rounds of:

    Look at context (MultiHeadAttention)
    Process features (FeedForward)
    Look again at richer context in the next block, and process again.
'''


