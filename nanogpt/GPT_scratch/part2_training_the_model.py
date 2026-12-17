import sys
from pathlib import Path

# Ensure this directory is in sys.path so part1 can be imported directly
sys.path.append(str(Path(__file__).resolve().parent))

import torch
from part1_defining_bigram_model import (
    BigramLanguageModel,
    decode,
    device,
    get_batch,
    vocab_size,
)

# --------------------------------------------------------------------------------------------------------------------
# 1. Instantiate Transformer Model & AdamW Optimizer
# --------------------------------------------------------------------------------------------------------------------
m = BigramLanguageModel(vocab_size)
m = m.to(device)

# Create a PyTorch optimizer (AdamW)
# we used gradient descent previously
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

# --------------------------------------------------------------------------------------------------------------------
# 2. Evaluation Loss Estimation Function (@torch.no_grad estimate_loss)
# --------------------------------------------------------------------------------------------------------------------
batch_size = 32
max_steps = 1000  # calibrated for fast training on CPU
eval_interval = 250
eval_iters = 20


@torch.no_grad()
def estimate_loss():
    m.eval()
    losses = {}
    for split in ("train", "val"):
        split_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split, batch_size=batch_size)
            _, loss = m(xb, yb)
            assert loss is not None
            split_losses[k] = loss.item()
        losses[split] = split_losses.mean().item()
    m.train()
    return losses


# --------------------------------------------------------------------------------------------------------------------
# 3. Training Loop (Mini-Batches & Gradient Descent via AdamW)
# --------------------------------------------------------------------------------------------------------------------

for steps in range(max_steps):
    # 1. Sample a batch of data (inputs xb and targets yb)
    xb, yb = get_batch("train", batch_size=batch_size)

    # 2. Forward pass: evaluate the loss
    logits, loss = m(xb, yb)

    # 3. Backward pass: zero gradients, compute gradients, and step optimizer
    optimizer.zero_grad(set_to_none=True)
    assert loss is not None
    loss.backward()
    optimizer.step()

    # Track train and validation loss periodically
    if steps % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {steps}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

losses = estimate_loss()
print(f"final: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

# --------------------------------------------------------------------------------------------------------------------
# 4. Text Generation / Autoregressive Sampling from Trained Model
# --------------------------------------------------------------------------------------------------------------------
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\n--- Generated text from trained Bigram model ---")

"""
try and increase the number of tokens (each token represents a character)
and you'll see the model is sort of making an improvement
"""
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
