import sys
from pathlib import Path

# Ensure this directory is in sys.path so part1 can be imported directly
sys.path.append(str(Path(__file__).resolve().parent))

import torch
from part1_defining_bigram_model import (
    BigramLanguageModel,
    decode,
    get_batch,
    vocab_size,
)

# ------------------------------------------------------------------------------------------------------
# 1. Instantiate the model
# ------------------------------------------------------------------------------------------------------
m = BigramLanguageModel(vocab_size)

# Create a PyTorch optimizer (AdamW)
# we used gradient descent previously
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

# ------------------------------------------------------------------------------------------------------
# 2. Training Loop
# ------------------------------------------------------------------------------------------------------
batch_size = 32
max_steps = 10000

for steps in range(max_steps):
    # 1. Sample a batch of data (inputs xb and targets yb)
    xb, yb = get_batch("train")

    # 2. Forward pass: evaluate the loss
    logits, loss = m(xb, yb)

    # 3. Backward pass: zero gradients, compute gradients, and step optimizer
    optimizer.zero_grad(set_to_none=True)
    assert loss is not None
    loss.backward()
    optimizer.step()

    # Track progress every 1,000 steps
    if steps % 1000 == 0:
        print(f"step {steps:5d} | loss: {loss.item():.4f}")

print(f"final loss: {loss.item():.4f}")

# ------------------------------------------------------------------------------------------------------
# 3. Generate text from the trained model
# ------------------------------------------------------------------------------------------------------
context = torch.zeros((1, 1), dtype=torch.long)
print("\n--- Generated text from trained Bigram model ---")

'''
try and increase the number of tokens (each token represents a character)
and you'll see the model is sort of making an improvement
'''
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))