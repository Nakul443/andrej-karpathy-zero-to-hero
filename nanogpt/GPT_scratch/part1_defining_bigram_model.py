from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

input_file = Path(__file__).resolve().parent / "input.txt"
with open(input_file, "r", encoding="utf-8") as f:
    text = f.read()

# print("length of dataset in characters: ", len(text))

# all unique characters that occur in the text
chars = sorted(set(text))
vocab_size = len(chars)

if __name__ == "__main__":
    print("".join(chars))
    print(vocab_size)


# ------------------------------------------------------------------
# 1. Tokenizing the input text
# ------------------------------------------------------------------

"""
tokenize means convert raw text as a string to some sequence of integers
since this is a character level model
we will translate individual characters into integers
"""

# create a mapping from characters to integers
stoi = {ch: i for i, ch in enumerate(chars)}  # maps {'a': 1, 'b': 2, .......}
itos = {
    i: ch for i, ch in enumerate(chars)
}  # maps stoi inversely {1: 'a', 2: 'b', ......}
encode = lambda s: [
    stoi[c] for c in s
]  # encoder: take a string, output a list of integers
decode = lambda l: "".join(
    [itos[i] for i in l]
)  # decoder: take a list of integers, output a string

# print(encode("hii there"))
# Output (based on placeholder chars): [2, 3, 3, 0, 5, 2, 1, 4, 1]

# print(decode(encode("hii there")))
# Output: hii there


# ------------------------------------------------------------------
# Encoder-decoder short note
# ------------------------------------------------------------------

# working of an encoder
# check: explanations.txt

# different types of tokenizers and how it would affect the working
# check: explanations.txt

# ------------------------------------------------------------------
# using the tokenizer on the entire names dataset
# ------------------------------------------------------------------

data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape, data.dtype) # output: torch.Size([1115394]) torch.int64
# print(data[:1000]) # output: below
"""
tensor([18, 47, 56, 57, 58,  1, 15, 47, 58, 47, 64, 43, 52, 39,  1, 44, 53, 56,
        43,  1, 43, 54, 43, 63, 47, 43, 54, 64, 47, 85,  1, 57, 52, 43, 58,  1,
        46, 43, 55, 43, 57,  1, 18, 47, 58, 57,  1, 43, 56, 58,  1, 58, 47, 58,
        ...
        (This will continue for exactly 1000 numbers)])
"""

# ------------------------------------------------------------------
# splitting the data into training and validation
# ------------------------------------------------------------------

n = int(0.9 * len(data))  # first 90% training data, rest validation
train_data = data[:n]
val_data = data[n:]


# ------------------------------------------------------------------------------------------------------
# pushing data into the transformer so it can train and learn those patterns
# -----------------------------------------------------------------------------------------------------

"""
we won't feed the entire text into the transformer all at once
that would be very computationally expensive
so when we train a transformer on a particular data set
we only work with chunks of the data set
and these chunks are a length and that maximum length is called block_size

"""

# explanation of get_batch
# ix = torch.randint(len(data) - block_size, (batch_size,))
# check: explanations.txt

# ------------------------------------------------------------------------------------------------------
# pushing data into the transformer so it can train and learn those patterns
# -----------------------------------------------------------------------------------------------------


torch.manual_seed(1337)
batch_size = 4  # how many independent sequences will we process in parallel?
block_size = 8  # what is the maximum context length for predictions? (no of tokens in each chunk)
n_embd = 32
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(split, batch_size=batch_size):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == "train" else val_data
    ix = torch.randint(
        len(data) - block_size, (batch_size,)
    )  # list of batch_size random start positions
    x = torch.stack([data[i : i + block_size] for i in ix])  # input window
    y = torch.stack(
        [data[i + 1 : i + block_size + 1] for i in ix]
    )  # same window shifted by 1
    x, y = x.to(device), y.to(device)
    return x, y


# ------------------------------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------------

# how get_batch works
# check: explanations.txt

# ------------------------------------------------------------------------------------------------------

# -----------------------------------------------------------------------------------------------------

xb, yb = get_batch("train")
if __name__ == "__main__":
    # print('inputs:')
    # print(xb.shape) # output: torch.Size([4, 8])
    # print(xb)
    # print('targets:')
    # print(yb.shape)
    print(yb)

# print('----')

for b in range(batch_size):  # batch dimension
    for t in range(block_size):  # time dimension
        context = xb[b, : t + 1]
        target = yb[b, t]
        # print(f"when input is {context.tolist()} the target: {target}")

"""
xb:
tensor([[24, 43, 58,  5, 57,  1, 46, 43],
        [44, 53, 56,  1, 58, 46, 39, 58],
        [52, 58,  1, 58, 46, 39, 58,  1],
        [25, 17, 27, 10,  0, 21,  1, 54]])

yb:
tensor([[43, 58,  5, 57,  1, 46, 43, 39],
        [53, 56,  1, 58, 46, 39, 58,  1],
        [58,  1, 58, 46, 39, 58,  1, 46],
        [17, 27, 10,  0, 21,  1, 54, 39]])
"""

# ------------------------------------------------------------------------------------------------------
# Implementing the bigram model
# -----------------------------------------------------------------------------------------------------

# Why did we add token_embedding and pos_embedding
# the need of having so many things separately
# check: explanations.txt

# ------------------------------------------------------------------------------------------------------
# Implementing the bigram model
# -----------------------------------------------------------------------------------------------------

# Instead of using just one attention head (Head),
# MultiHeadAttention runs multiple heads in parallel and combines their results.


class MultiHeadAttention(nn.Module):
    """multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):

        # go through output of each head and concatenate it
        out = torch.cat([h(x) for h in self.heads], dim=-1)

        # mixes the outputs of all the heads together after they have been glued side by side
        out = self.proj(out)
        return out
        # dim = -1 glues heads size-by-side


# after the data has been gathered with self-attention
# we use feed forward to think on all of it individually
class FeedForward(nn.Module):
    """a small MLP applied to every token separately:
    linear (widen), non-linearity, linear (shrink back)"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            # multiplied by 4 cuz multiplied by 4 because the original Transformer paper uses an inner layer
            # 4× wider than the model dimension (512 → 2048).
            # The wider middle gives each token more room to compute,
            # then the second Linear projects it back down to n_embd so it can be added to x in the residual connection.
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


# check explanations_part2.py
class Block(nn.Module):
    """Transformer lock: communication followed by computation"""

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimensions
        # n_head: no of heads
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.sa(x)  # residual
        x = x + self.ffwd(x)  # residual
        return x


class BatchNorm1d:
    # dim - number of dimensions
    # momentum - controls how fast running buffers update
    # (0.1 here means 90% old + 10% new batch, unlike the 0.001 rate in your earlier snippet).
    # self.training = True switches between training mode (use current batch stats)
    # and evaluation/inference mode (use saved running stats).
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True

        # parameters (trained with backprop)
        self.gamma = torch.ones(
            dim
        )  # gain/scale (multiplier) : matching bngain from part3
        self.beta = torch.zeros(dim)  # bias : matching bnbias from part3

        """
        Why Moving Averages Don't Need Gradients (With Example):

        - Gradient descent updates parameters like weights, gamma, and beta to reduce the loss (loss.backward()).
        - Moving averages (running_mean and running_var) do not appear inside the loss formula;
          they are just a running summary of batch statistics for evaluation/inference.
        - If PyTorch tracked gradients on running_mean and running_var, two problems happen:
            1. PyTorch builds an unnecessary computation graph across training steps, wasting memory and compute.
            2. You have no loss gradient telling running_mean how to reduce loss—it is updated by a fixed formula, not backpropagation.
        """

        # buffers (trained with a running 'momentum update')
        # store moving averages without needing gradients
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # calculate the forward pass
        if self.training:
            xmean = x.mean(0, keepdim=True)  # batch mean
            xvar = x.var(0, keepdim=True, unbiased=True)  # batch variance
        else:
            xmean = self.running_mean
            xvar = self.running_var

        # normalize to unit variance
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # the normalized value
        self.out = self.gamma * xhat + self.beta  # shifts the center

        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * xmean
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table

        self.token_embedding_table = nn.Embedding(
            vocab_size, n_embd
        )  # turns each token ID into a 32-number vector

        # Gives each position (0 to T-1) its own 32-number vector (pos_emb of shape (T, 32))
        # so the model knows where a character sits in the chunk, not just what character it is.
        # Gives each character a private vector of n_embd features to describe what it is.
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # check explanations_part2.py
        self.blocks = nn.Sequential(
            Block(n_embd, n_head=4), Block(n_embd, n_head=4), Block(n_embd, n_head=4)
        )

        # self.sa_head = MultiHeadAttention(4, n_embd // 4) # 4 heads of 8 dimensional self attention

        # self.ffwd = FeedForward(n_embd)

        # A linear layer that converts each 32-number vector into vocab_size raw guess scores
        # (logits of shape (B, T, vocab_size)).
        # takes final processed features after all layers
        # and translates them into scores for every possible next character
        self.lm_head = nn.Linear(n_embd, vocab_size)

    # idea behind idx
    """
    so what idx will do is
    every single integer in the input (xb)
    will refer to the embedding table defined in __init__
    and pluck out the row from the embedding table corresponding to its index

    eg:
    idx = 24
    will pluck out 24th row and so on

    so
    we'll pluck all the rows from xb
    and arrange them in the form (B,T,C)
    """

    # You give it input tokens (idx), and it gives back guesses (logits).
    # If you also give it the real next tokens (targets),
    # it checks how wrong the guesses were and gives you a mistake score (loss).

    # forward makes guesses (logits): It looks up each character in the table and gives scores for what might come next.

    # ------------------------------------------------------------------------------------------------------
    # flow of forward function
    # -----------------------------------------------------------------------------------------------------

    # flow of the forward function below:
    # check: explanations.txt

    # ------------------------------------------------------------------------------------------------------
    # flow of forward function
    # -----------------------------------------------------------------------------------------------------

    def forward(self, idx, targets=None):
        # idx shape: 2D (B, T)
        B, T = idx.shape

        # idx and targets are both (B, T) tensor of integers = (no of sequences in parallel, current sequence length)
        tok_emb = self.token_embedding_table(
            idx
        )  # (B, T, C) = (batch_size, block_size, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )  # (T, C)
        x = (
            tok_emb + pos_emb
        )  # Adds the character meaning and position info together ((B, T, 32)).
        x = self.blocks(x)  # apply one head of self-attention
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            # look at the comments above
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(
                logits, targets
            )  # this measures the quality of logits wrt targets

        # why we will change the dimensions: what cross_entropy expects
        """
        F.cross_entropy expects questions lined up as rows (N, C) and answers lined up as a 1D list (N,),
        rather than nested inside a 2D grid of sequences.
        The final loss it gives back is just one single number (the average error across all 32 questions).
        """

        # what cross_entropy does
        """
        # Reshapes logits (B, T, C) and targets (B, T) into (B*T, C) and (B*T,) so each token position is treated as a prediction.
            by using .view()
        # Applies softmax (exponentiating logits and dividing by their row sum) to convert raw scores into
            probabilities across all C characters.
        # Selects the predicted probability assigned to the true next token from targets.
        # Computes the negative log (-log(p)) of that target probability so low probabilities on the right token incur a high loss.
        # Averages those negative log-likelihood values across all B * T positions to produce the final scalar loss.
        """

        return logits, loss

    # Starts a function that makes new text.
    # idx is the characters you already have,
    # and max_new_tokens is how many new characters you want to add.
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # idx should not be more than blocksize cuz then the embedding table will go out of scope
            idx_cond = idx[:, -block_size:]

            # get the predictions
            # feeds current characters (idx) into the model to get next-character guesses(logits)
            logits, loss = self(idx_cond)

            # focus only on the last time step
            # has guesses for every character in the line so far.
            # -1 grabs only the guess for the very last character,
            # because that's the spot where the next character goes.
            logits = logits[:, -1, :]  # becomes (B, C)

            # apply softmax to get probabilities
            # Turns those raw guess scores into clean percentages (probabilities) that add up to 100% (1.0)
            probs = F.softmax(logits, dim=-1)  # (B, C)

            # sample from the distribution
            # Picks 1 next character randomly using those percentages
            # higher percentage means a better chance of getting picked, not a guarantee.
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx

        # example of how the loop works
        # check: explanations.txt


# -----------------------------------------------------------------------------------------------------------------------------
# what the head class does
# -----------------------------------------------------------------------------------------------------------------------------

# what the head class does
# check: explanations.txt

# -----------------------------------------------------------------------------------------------------------------------------
# what the head class does
# -----------------------------------------------------------------------------------------------------------------------------

class Head(nn.Module):
    """one head of self-attention"""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B,T,C)
        q = self.query(x)  # (B,T,C)
        # compute attention scores ("affinities")
        wei = (
            q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        )  # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        # perform the weighted aggregation of the values
        v = self.value(x)  # (B,T,C)
        out = wei @ v  # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out


# For example:
# vocab_size = 65
# xb = torch.randint(0, vocab_size, (4, 8))
# yb = torch.randint(0, vocab_size, (4, 8))

m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb)


#--------------------------------------------------------------------------------------------------------------------

# Raw Text & Char Tokenizer (stoi/itos) 
# →
# → Batching & Shifted Targets (xb, yb) 
# →
# → Baseline Bigram Table (Direct Token Lookup) 
# →
# → Token Embeddings + Position Embeddings (tok_emb + pos_emb) 
# →
# → Causal Masking Math Trick (tril with -inf + Softmax) 
# →
# → Single-Head Self-Attention (Head: Q, K, V scaled dot-product) 
# →
# → Multi-Head Self-Attention (MultiHeadAttention: Parallel Heads + Projection) 
# →
# → Feed-Forward Network (FeedForward: Per-token 4x MLP) 
# →
# → Residual / Skip Connections (x = x + ...) 
# →
# → Transformer Block (Block: Attention + FeedForward + Residuals) 
# →
# → Deep Transformer (Stacked Blocks) 
# →
# → LM Head Classifier 
# →
# → Cross-Entropy Loss / Autoregressive Sampling
# adding batchnorm layer