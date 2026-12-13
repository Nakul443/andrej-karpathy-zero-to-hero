"""
Makemore Part 5: Deep MLP with BatchNorm1d Layers

In part4, we built a deep 6-layer MLP and had to carefully tune manual Kaiming initialization
(1/sqrt(fan_in)) and a gain multiplier (5/3 for tanh) to prevent activations and gradients
from vanishing or exploding across depth.

In this file, we insert BatchNorm1d layers into that deep network:
  Linear(bias=False) -> BatchNorm1d -> Tanh
and train the model fully (200,000 steps), evaluating train/dev loss and generating predictions!
"""
# Video: TODO(user): timestamp link
# Reading order: part1 -> part2 -> part3 -> part4 -> part5
# New in this part: TODO
# Deliberately NOT done (and why): TODO

import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------------
# 1. Load dataset & build vocabulary
# --------------------------------------------------------------------------------------------------

names_file = Path(__file__).resolve().parent.parent / "names.txt"
with open(names_file, "r") as f:
    words = f.read().splitlines()

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}  # {a: 1, b: 2, ...}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}  # {1: a, 2: b, ...}
vocab_size = len(itos)  # 27 characters

# --------------------------------------------------------------------------------------------------
# 2. Build dataset splits (80% train, 10% dev, 10% test)
# --------------------------------------------------------------------------------------------------

block_size = 3  # context length: how many characters to take to predict the next one


def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size  # start of a name: three '.' characters
        for ch in w + ".":
            ix = stoi[ch]  # character to predict
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]  # slide the window
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


random.seed(42)
shuffled_words = words.copy()
random.shuffle(shuffled_words)

n1 = int(0.8 * len(shuffled_words))  # cutoff for 80%
n2 = int(0.9 * len(shuffled_words))  # cutoff for 90%

Xtr, Ytr = build_dataset(shuffled_words[:n1])
Xdev, Ydev = build_dataset(shuffled_words[n1:n2])
Xte, Yte = build_dataset(shuffled_words[n2:])

# generator for parameter initialization
g = torch.Generator().manual_seed(2147483647)  # for reproducibility


# --------------------------------------------------------------------------------------------------
# 3. Modular Layer Classes
# --------------------------------------------------------------------------------------------------


class Linear:
    def __init__(self, fan_in, fan_out, bias=True):
        # Kaiming normalizer: output variance stays near 1 when inputs have variance 1
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5
        # Note: When BatchNorm1d immediately follows a Linear layer, the Linear bias is redundant!
        # BatchNorm subtracts the batch mean, which cancels out any constant bias added before it.
        # BatchNorm's own learnable beta parameter takes over the shifting role.
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True

        # Learnable parameters (trained via backpropagation)
        self.gamma = torch.ones(dim)  # scale multiplier (starts at 1)
        self.beta = torch.zeros(dim)  # shift offset (starts at 0)

        # Buffers: running statistics updated with momentum, NOT trained with gradients
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # Calculate forward pass
        if self.training:
            xmean = x.mean(0, keepdim=True)  # batch mean
            xvar = x.var(0, keepdim=True, unbiased=True)  # batch variance
        else:
            xmean = self.running_mean
            xvar = self.running_var

        # Normalize to zero mean and unit variance, then scale & shift
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta

        # Update running buffers during training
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


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


# --------------------------------------------------------------------------------------------------
# 4. Constructing the Deep MLP with BatchNorm1d
# --------------------------------------------------------------------------------------------------
# Key architectural change from part4:
# 1. Every hidden Linear layer is followed by a BatchNorm1d layer before Tanh:
#    Linear(bias=False) -> BatchNorm1d -> Tanh
# 2. Linear layers have bias=False because BatchNorm1d's beta handles the bias shift,
#    and subtracting the mean in BatchNorm cancels out any preceding linear bias anyway.
# 3. The final output layer does NOT use BatchNorm (we need raw logits for cross_entropy).

n_embd = 10  # embedding dimensions for each character
n_hidden = 100  # number of neurons in hidden layers
g = torch.Generator().manual_seed(2147483647)

C = torch.randn(vocab_size, n_embd, generator=g)  # (27, 10)

layers = [
    Linear(n_embd * block_size, n_hidden, bias=False),
    BatchNorm1d(n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden, bias=False),
    BatchNorm1d(n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden, bias=False),
    BatchNorm1d(n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden, bias=False),
    BatchNorm1d(n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden, bias=False),
    BatchNorm1d(n_hidden),
    Tanh(),
    Linear(n_hidden, vocab_size, bias=True),  # output layer has bias, no BatchNorm
]

with torch.no_grad():
    # Last layer: scale down weights so predictions start neutral / uniform at step 0
    # Avoids the "hockey stick" loss spike, ensuring initial loss ≈ -ln(1/27) ≈ 3.29
    layers[-1].weight *= 0.1
    # NOTE: With BatchNorm, we do NOT need to manually tune gain (* 5/3) on the hidden layers!
    # BatchNorm dynamically guarantees unit variance before Tanh at every single layer.

# Collect all learnable parameters
parameters = [C] + [p for layer in layers for p in layer.parameters()]
print(f"Total parameters: {sum(p.nelement() for p in parameters)}")
for p in parameters:
    p.requires_grad = True


# --------------------------------------------------------------------------------------------------
# 5. Training the Deep Network
# --------------------------------------------------------------------------------------------------

max_steps = 200000
batch_size = 32
lossi = []
ud = []  # track update-to-data ratio over time

for i in range(max_steps):
    # Minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix]

    # Forward pass
    emb = C[Xb]  # (32, 3, 10)
    x = emb.view(emb.shape[0], -1)  # (32, 30)
    for layer in layers:
        x = layer(x)
    loss = F.cross_entropy(x, Yb)

    # Backward pass
    for layer in layers:
        layer.out.retain_grad()
    for p in parameters:
        p.grad = None
    loss.backward()

    # Update: learning rate schedule (decay by 10x after 100k steps)
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        assert p.grad is not None
        p.data += -lr * p.grad

    # Track stats
    if i % 10000 == 0:
        print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
    lossi.append(loss.log10().item())

    # Log update-to-data ratio for the first 1,000 steps
    if i < 1000:
        with torch.no_grad():
            ud.append(
                [
                    ((lr * p.grad.std()) / p.data.std()).log10().item()
                    for p in parameters
                    if p.grad is not None
                ]
            )


# --------------------------------------------------------------------------------------------------
# 6. Diagnostic Plots
# --------------------------------------------------------------------------------------------------

plots_dir = Path(__file__).resolve().parent

# Plot 1: Activation Distribution
plt.figure(figsize=(20, 4))
legends = []
for i, layer in enumerate(layers[:-1]):
    if isinstance(layer, Tanh):
        t = layer.out
        print(
            f"layer {i:2d} ({layer.__class__.__name__:10s}): mean {t.detach().mean():+.2f}, "
            f"std {t.detach().std():.2f}, saturated: {(t.detach().abs() > 0.97).float().mean() * 100:.2f}%"
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"layer {i} ({layer.__class__.__name__})")
plt.legend(legends)
plt.title("activation distribution (with BatchNorm1d)")
output_path = plots_dir / "bn_activation_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved activation distribution plot to: {output_path}")
plt.close()

# Plot 2: Activation Gradient Distribution
plt.figure(figsize=(20, 4))
legends = []
for i, layer in enumerate(layers[:-1]):
    if isinstance(layer, Tanh):
        t = layer.out.grad
        assert t is not None
        print(
            f"layer {i:2d} ({layer.__class__.__name__:10s}): mean {t.detach().mean():+f}, "
            f"std {t.detach().std():e}"
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"layer {i} ({layer.__class__.__name__})")
plt.legend(legends)
plt.title("activation gradient distribution (with BatchNorm1d)")
output_path = plots_dir / "bn_gradient_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved gradient distribution plot to: {output_path}")
plt.close()

# Plot 3: Weights Gradient Distribution
plt.figure(figsize=(20, 4))
legends = []
for i, p in enumerate(parameters):
    t = p.grad
    if p.ndim == 2:
        assert t is not None
        print(
            f"weight {tuple(p.shape)!s:10s} | mean {t.detach().mean():+f} | "
            f"std {t.detach().std():e} | grad:data ratio {t.detach().std() / p.detach().std():e}"
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"{i} {tuple(p.shape)}")
plt.legend(legends)
plt.title("weights gradient distribution (with BatchNorm1d)")
output_path = plots_dir / "bn_weights_gradient_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved weights gradient distribution plot to: {output_path}")
plt.close()

# Plot 4: Update-to-Data Ratio over Time
plt.figure(figsize=(20, 4))
legends = []
for i, p in enumerate(parameters):
    if p.ndim == 2:
        plt.plot([ud[j][i] for j in range(len(ud))])
        legends.append(f"param {i}")
plt.plot([0, len(ud)], [-3, -3], "k")  # target ~1e-3
plt.legend(legends)
plt.title("update-to-data ratio over time (with BatchNorm1d)")

output_path = plots_dir / "bn_update_to_data_ratio.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved update-to-data ratio plot to: {output_path}")
plt.close()


# --------------------------------------------------------------------------------------------------
# 7. Evaluation (Inference Mode)
# --------------------------------------------------------------------------------------------------
# Important: Switch all BatchNorm1d layers to evaluation mode!
# During training: uses batch mean and variance (self.training = True)
# During testing / sampling: uses saved running_mean and running_var (self.training = False)

for layer in layers:
    if isinstance(layer, BatchNorm1d):
        layer.training = False


@torch.no_grad()
def split_loss(split):
    x, y = {
        "train": (Xtr, Ytr),
        "val": (Xdev, Ydev),
        "test": (Xte, Yte),
    }[split]
    emb = C[x]
    x = emb.view(emb.shape[0], -1)
    for layer in layers:
        x = layer(x)
    loss = F.cross_entropy(x, y)
    print(f"{split:5s} loss: {loss.item():.4f}")


print("\n--- Final Evaluation ---")
split_loss("train")
split_loss("val")


# --------------------------------------------------------------------------------------------------
# 8. Sampling / Generating New Names from the Trained Model
# --------------------------------------------------------------------------------------------------

print("\n--- Generated Names ---")
g_sample = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    out = []
    context = [0] * block_size  # start with "..."
    while True:
        # Forward pass for a single example (1, block_size)
        emb = C[torch.tensor([context])]  # (1, block_size, n_embd)
        x = emb.view(emb.shape[0], -1)
        for layer in layers:
            x = layer(x)
        probs = F.softmax(x, dim=1)

        # Sample the next character from the distribution
        ix = torch.multinomial(probs, num_samples=1, generator=g_sample).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:  # '.' character indicates end of name
            break

    print("".join(itos[i] for i in out[:-1]))
