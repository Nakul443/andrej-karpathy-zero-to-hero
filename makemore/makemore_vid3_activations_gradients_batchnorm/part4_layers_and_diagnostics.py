"""
summary of part 3 and a more structured code into modules or classes

this way it'll make it easier to create long networks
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

chars = sorted(list(set("".join(words))))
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
            ix = stoi[ch]  # the character we want to predict
            X.append(context)
            Y.append(ix)
            context = context[1:] + [
                ix
            ]  # slide the window: drop the oldest, add the new one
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
# 3. Modular Layer Classes (PyTorch-ifying the architecture)
# --------------------------------------------------------------------------------------------------


class Linear:
    # fan_in - number of input features per row
    # fan_out - number of output features (neurons)
    def __init__(self, fan_in, fan_out, bias=True):

        # fan_in**0.5 is kaiming init so that output variance stays near 1 when inputs have variance 1
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5

        # usually this bias doesn't matter when we use a BatchNorm layer cuz the layer subtracts the mean anyway
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    # list of learnable tensors in this layer
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


# A BatchNorm1d layer normalizes each feature column across a batch of examples,
# applies learnable scale and shift, and tracks running statistics for evaluation.
class BatchNorm1d:
    # dim - number of dimensions
    # momentum - controls how fast running buffers update
    # (0.1 here means 90% old + 10% new batch, unlike the 0.001 rate in the part 3 code).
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


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


"""
Why non-linearities (like Tanh) matter:
What if you didn't use the tanh activations and had just a bunch of linear layers?

- If you have a stack of only linear layers, the entire network collapses mathematically
  into a single linear layer: (x @ W1 + b1) @ W2 + b2 = x @ (W1 @ W2) + (b1 @ W2 + b2) = x @ W_combined + b_combined.
- Training 10 stacked linear layers without activation functions has the exact same representation power
  as training just one single linear layer.
- The Tanh activation functions introduce non-linearity, which allows this "sandwich" to approximate complex functions
  and turn into a true deep neural network.
"""


# --------------------------------------------------------------------------------------------------
# 4. Constructing the Deep MLP (6 layers deep)
# --------------------------------------------------------------------------------------------------
# Note: BatchNorm1d is defined above (as Karpathy does to build out PyTorch-like modules),
# but we intentionally construct this deep MLP using ONLY Linear and Tanh first.
# This lets us inspect manual Kaiming initialization and gain tuning across depth before adding BatchNorm.

n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 100  # the number of neurons in the hidden layer of the MLP
g = torch.Generator().manual_seed(2147483647)  # for reproducibility

C = torch.randn(
    vocab_size, n_embd, generator=g
)  # shape: [27,10], 10 embedding numbers per character
layers = [
    Linear(n_embd * block_size, n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden),
    Tanh(),
    Linear(n_hidden, n_hidden),
    Tanh(),
    Linear(n_hidden, vocab_size),
]

# --------------------------------------------------------------------------------------------------
# 5. Initialization Adjustments & Parameter Collection
# --------------------------------------------------------------------------------------------------

"""
THIS IS EXACTLY WHAT THE PARAMETERS TABLE CONTAINS

no. of weights and biases in each linear layer:

1st layer: Linear(30,100): weight = shape[30,100], bias = shape[100]
2nd layer: Linear(100,100): weight = shape[100,100], bias = shape[100]
.
.
.
.
.
Last layer: Linear(100,27): weight = shape[100,27], bias = shape[27]
"""

# These lines fine-tune the starting scale of weights right before training:
# 1. Output layer: scaled down (* 0.1) so predictions are neutral at step 0 (avoids "hockey stick" loss).
# 2. Hidden layers: boosted (* 5/3) to counteract the squashing effect of Tanh activations.
with torch.no_grad():
    # last layer: make less confident
    layers[-1].weight *= 0.1
    # all other layers: apply gain
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            layer.weight *= 5 / 3  # (gain for tanh is 5/3)


# why did we scale down the last layer
"""
We scaled down the last layer (`layers[-1].weight *= 0.1` or in earlier files `* 0.01`)
to prevent the network from being **confidently wrong at step 0**, which avoids the **"hockey stick" loss curve**.

Here is the exact chain of cause and effect:

---

### 1. What happens without scaling down the last layer?

The last layer connects the hidden neurons to the 27 vocabulary characters:
logits = h @ W(last) + b(last)

W(last) is initialized with standard random numbers:
* Because each output score is a sum of 100 multiplied inputs, the raw **logits end up with a wide spread**
    (e.g., values like -12, +3, +15).
* These large numbers pass through **Softmax** (e^logit / sigma(e^logit))
* Softmax exponentiates those numbers: e^15 (approx 3,269,017)
* **The result:** The network assigns **approx 99% probability to a single random character**,
    and **near 0%** to the other 26 characters!

---

### 2. The Penalty: Confidently Wrong

At step 0, the network has seen zero data—it is guessing purely by random luck.
* If it confidently guesses `'z'` with 99.9% probability, but the true character was `'a'`,
    the probability assigned to `'a'` is near zero (e.g. $10^{-7}$).
* The cross-entropy loss formula is:
  Loss = -ln(P(correct) = -ln(10^-7) = approx 16.1
* This causes the initial loss to blow up to around 15 to 25+

In the training curve, this creates the classic **"hockey stick"**:
    a massive vertical spike at step 0,
    followed by thousands of wasted iterations where the network isn't learning language patterns
    it is just struggling to squash down those oversized output weights.

---

### 3. What happens when we scale it down (`* 0.1`)?

By multiplying the last layer weights by a small number ($0.1$ or $0.01$):
1. **Logits stay near zero**: At step 0, all 27 logits will be close to $0.0$.

2. **Softmax outputs an even, uniform spread**:
   e^0 = 1 => P approx 1/27 approx 0.037 for every character

3. **Loss starts at the theoretical uniform baseline**:
   Loss = -ln(1/27) = ln(27) = approx 3.2958

---

### Summary in One Sentence

We scale down the last layer so that at step 0,
the untrained network makes **neutral, uniform guesses** (loss = 3.3 approx)
instead of **loud, wildly confident wrong guesses** (loss = 20+ approx),
saving the optimizer from wasting its first thousands of steps un-learning random initialization noise.
"""

# why does the network guess 99.9% to one character and very low to another?
"""
This happens because **Softmax uses an exponential function (e^x)**,
and exponentials grow **explosively fast**.
Even a small difference in logits turns into a gigantic difference in probabilities.

Let's look at a concrete, step-by-step example with real numbers.

---

### Step 1: Look at the raw output of the last layer (Logits)

Remember how logits are computed:
logits = h @ W(last) + b(last)

Each logit is a dot product of **100 numbers** from h multiplied by **100 random weights** from W. 
Because you add 100 random numbers together, the sums don't stay near 0. They spread out widely!

To see the math clearly, imagine an example with just 4 characters instead of 27:
Suppose the 4 random output scores (logits) turn out to be:
```text
Character 'a':   0.0
Character 'b':   2.0
Character 'c':  -1.0
Character 'd':  12.0   <-- Just by random luck, this one got a high score
```

At first glance, `12.0` vs `0.0` or `2.0` doesn't look infinitely far apart. But watch what happens in the next step.

---

### Step 2: Softmax takes e^x (Exponentiation)

To turn scores into positive numbers, softmax computes e^logit:

* For `'a'`: e^0.0 = 1.0
* For `'b'`: e^2.0 = approx 7.39
* For `'c'`: e^-1.0 = approx 0.37
* For `'d'`: e^12.0 = approx 162,754.79

Look at that gap! 
Because $e^x$ doubles every ~0.69 and explodes exponentially,
**$162,754$ completely crushes $1.0$, $7.39$, and $0.37$**.
They look like tiny specks of dust next to a skyscraper.

---

### Step 3: Softmax Normalizes (Divides by the sum)

Now softmax divides each number by the total sum so they add up to $1.0$ (100%):

Total Sum = 1.0 + 7.39 + 0.37 + 162,754.79 = 162,763.55

Now look at the final probabilities:

P('a') = 1/162,763.55 = approx 0.0006%
P('b') = 7.39/162,763.55 = approx 0.0045%
P('c') = 0.37/162,763.55 = approx 0.0002%
P('d') = 162,754.79/162,763.55 = approx 99.995%

---

### Why this is a disaster at Step 0

1. **It's pure random luck:** The network has never trained.
    It gave `'d'` a 99.995% chance only because its initial random weights happened to add up to 12.0.
2. **If the real target was `'a'`:**
   The network gave `'a'` a probability of 0.000006.
   The loss for this example is:
   loss = -ln(0.000006) = approx 12.02
3. Across a whole batch where the network is blindly guessing with 99%+ confidence on the wrong letters,
the total loss blows up to **15, 20, or 25+**.

---

### What happens when you scale down by `0.1` or `0.01`?

If you shrink the last weights, the logits don't spread between $-10$ and $+12$.
Instead, they all stay near 0 (e.g., `0.05`, `-0.02`, `0.01`, `-0.04`).

Watch what happens to the math:
* $e^{0.05} = approx 1.05$
* $e^{-0.02} = approx 0.98$
* $e^{0.01} = approx 1.01$
* $e^{-0.04} = approx 0.96$

None of the numbers can dominate the others! 
Every character gets roughly **25%** probability (or 1/27 or 3.7% across 27 characters), which gives the healthy baseline loss:
    loss = -ln(1/27) = approx 3.3
"""


"""
parameters = [C]  # start with the embedding table C

for layer in layers:              # go through each layer
    for p in layer.parameters(): # take each tensor (like weight, bias) from that layer
        parameters.append(p)     # add it straight into the single parameters list
"""

# puts all learnable tensors into one flat list so the training loop can reset gradients and update weights in one pass
parameters = [C] + [p for layer in layers for p in layer.parameters()]

print(sum(p.nelement() for p in parameters))  # number of parameters in total
for p in parameters:
    p.requires_grad = True

# --------------------------------------------------------------------------------------------------
# 6. Diagnostic Training Loop (first 1,001 steps)
# --------------------------------------------------------------------------------------------------
# Note: Instead of running 200,000 steps to train the network, we run only the first 1,001 steps
# (the loop breaks at i >= 1000) and call layer.out.retain_grad().
# This allows us to inspect the health of activations (layer.out) and gradients (layer.out.grad, p.grad)
# early in training. The activation and gradient plots below show the LAST step run (i = 1000);
# the update-to-data plot covers all 1,001 steps.

max_steps = 200000
batch_size = 32
lossi = []
ud = []  # track how fast weights change over training time

for i in range(max_steps):
    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y

    # forward pass
    emb = C[Xb]  # embed the characters into vectors
    x = emb.view(emb.shape[0], -1)  # concatenate the vectors
    for layer in layers:
        x = layer(x)
    loss = F.cross_entropy(x, Yb)  # loss function

    # backward pass
    for layer in layers:
        layer.out.retain_grad()  # retain gradient on intermediate activation tensors for inspection
    for p in parameters:
        p.grad = None
    loss.backward()

    # update
    lr = 0.1 if i < 100000 else 0.01  # step learning rate decay
    for p in parameters:
        assert p.grad is not None
        p.data += -lr * p.grad

    # track stats
    if i % 10000 == 0:  # print every once in a while
        print(f"{i:7d}/{max_steps:7d}: {loss.item():.4f}")
    lossi.append(loss.log10().item())
    with torch.no_grad():
        assert p.grad is not None
        ud.append(
            [
                ((lr * p.grad.std()) / p.data.std()).log10().item()
                for p in parameters
                if p.grad is not None
            ]
        )

    if i >= 1000:
        break  # deliberately break after the first 1,001 steps so we can inspect early activations and gradients (instead of training for 200,000 steps)


# --------------------------------------------------------------------------------------------------
# 7. Diagnostic 1: Activation Distribution (layer.out)
# --------------------------------------------------------------------------------------------------

"""
AIM OF THIS HISTOGRAM:
1. Check the forward pass signal strength across depth:
   - Does the spread (std) stay stable (~0.65 - 0.70) from layer 1 to layer 9,
     or does it vanish (collapse to 0.0) or explode (slam into 1.0)?
2. Check for neuron saturation:
   - Are neurons getting stuck at -1.0 or +1.0 where tanh flattens out?
   - If a neuron is saturated (|t| > 0.97), its derivative is (1 - t^2) ≈ 0, which kills the gradient!
   - We want >90% of neurons in the active curved region where gradients can flow.
3. Verify that Kaiming init (1/sqrt(fan_in)) + Tanh gain (5/3) properly balance each other.

Summary in one line:
"Did the forward signal survive all layers without getting squashed to zero or saturated to the walls?"
"""

plt.figure(figsize=(20, 4))  # width and height of the plot
legends = []
for i, layer in enumerate(layers[:-1]):  # note: exclude the output layer
    if isinstance(layer, Tanh):
        t = layer.out
        print(
            "layer %d (%10s): mean %+.2f, std %.2f, saturated: %.2f%%"
            % (
                i,
                layer.__class__.__name__,
                t.detach().mean(),
                t.detach().std(),
                (t.detach().abs() > 0.97).float().mean() * 100,
            )
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"layer {i} ({layer.__class__.__name__})")
plt.legend(legends)
plt.title("activation distribution")

# Save plot to an image file so it can be viewed in VS Code
plots_dir = Path(__file__).resolve().parent
output_path = plots_dir / "activation_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved histogram plot to: {output_path}")
plt.close()


r"""
Diagnostic 1 Analysis:

Terminal Output:
```text
layer 1 (      Tanh): mean -0.02, std 0.75, saturated: 20.25%
layer 3 (      Tanh): mean -0.00, std 0.69, saturated: 8.38%
layer 5 (      Tanh): mean +0.00, std 0.67, saturated: 6.62%
layer 7 (      Tanh): mean -0.01, std 0.66, saturated: 5.47%
layer 9 (      Tanh): mean -0.02, std 0.66, saturated: 6.12%
```

---

### Understanding the Histogram Axes
* **X-axis: The Activation Value (t = tanh(x))**
  - Range: Always strictly bounded between -1.0 and +1.0 (output range of tanh).
  - -1.0: Neuron is firing at minimum (fully negative).
  - 0.0: Neuron is completely neutral/centered.
  - +1.0: Neuron is firing at maximum (fully positive).

* **Y-axis: Probability Density (Relative frequency)**
  - Because `density=True`, the y-axis shows the relative concentration of neurons producing that activation value.
  - A tall, clean peak at 0.0 means neurons are centered and diverse.
  - Flat tails near -1.0 and +1.0 mean neurons are not jammed against the walls.

---

### What the 3 Metrics Tell Us
1. **`mean ≈ 0.00` across all layers:**
   - The activations entering every layer are perfectly centered around zero.
   - Symmetrical treatment for positive and negative inputs; no arbitrary bias direction.

2. **`std ≈ 0.66 to 0.75` (Signal Stability):**
   - As activations travel forward through all 5 hidden layers (0.75 -> 0.69 -> 0.67 -> 0.66 -> 0.66),
     the spread remains completely stable.
   - The signal neither vanishes (collapsing to 0.0) nor explodes (slamming into 1.0).

3. **`saturated: about 5% to 8%` in layers 3 to 9, about 20% in layer 1 (Gradients Stay Alive):**
   - A neuron is saturated when $|t| > 0.97$.
   - When $|t| > 0.97$, the local derivative $1 - t^2 \approx 0.0$, which destroys the backward gradient.
   - Here, only ~6% of activations in layers 3 to 9 are in the saturated tails (about 20% in layer 1); over 90% of neurons in those layers operate in the active curved region.

---

### Target Ranges for Tanh at Initialization

| Metric | Bad (Too Low) | **Ideal / Target** | Bad (Too High) |
|---|:---:|:---:|:---:|
| **`mean`** | $< -0.1$ (shifted negative) | **$\approx 0.00$** | $> +0.1$ (shifted positive) |
| **`std`** | $< 0.30$ (signal vanishing) | **$0.60 - 0.70$** | $> 0.85$ (signal exploding) |
| **`saturated`** | $0\%$ (completely linear, non-linearity unused) | **$3\% - 8\%$** | $> 25\%$ (dead gradients, saturation) |

---

### Why the 5/3 Gain is Working:
- `Linear` weights are initialized with $1 / \sqrt{\text{fan\_in}}$ (Kaiming normalizer) to preserve input variance.
- But $\tanh$ is a squashing function that shrinks variance.
- Multiplying by $5/3 \approx 1.67$ boosts the weights just enough to counteract the squashing effect of $\tanh$.
- Without that $5/3$ boost, the curves would get progressively narrower and taller layer-by-layer until layer 9 collapses into a single spike at zero.
"""


# --------------------------------------------------------------------------------------------------
# 8. Diagnostic 2: Activation Gradient Distribution (layer.out.grad)
# --------------------------------------------------------------------------------------------------

"""
AIM OF THIS HISTOGRAM:
1. Check the backward pass learning signal across depth:
   - Gradients flow in reverse: layer 9 -> 7 -> 5 -> 3 -> 1.
   - Does the gradient shrink to zero (vanishing gradient) before reaching early layers,
     or explode to infinity?
2. Verify gradient consistency across depth:
   - All layers should show matching bell curves centered at 0.0 with std in the same order
     of magnitude (~3e-4 to 4e-4).
   - Confirms layer 1 receives just as clear a learning signal as layer 9.

Summary in one line:
"Did the backward learning signal reach all layers without vanishing or exploding?"
"""

plt.figure(figsize=(20, 4))  # width and height of the plot
legends = []
for i, layer in enumerate(layers[:-1]):  # note: exclude the output layer
    if isinstance(layer, Tanh):
        t = layer.out.grad
        assert t is not None
        print(
            "layer %d (%10s): mean %+f, std %e"
            % (i, layer.__class__.__name__, t.detach().mean(), t.detach().std())
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"layer {i} ({layer.__class__.__name__})")
plt.legend(legends)
plt.title("gradient distribution")

# Save plot to an image file so it can be viewed in VS Code
output_path = plots_dir / "gradient_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved gradient histogram plot to: {output_path}")
plt.close()


r"""
Diagnostic 2 Analysis:

The plot `gradient_distribution.png` displays the probability density of gradients (`layer.out.grad`)
flowing backward through each `Tanh` layer on the last step of the loop (i = 1000).

In the forward pass, activations travel: layer 1 -> 3 -> 5 -> 7 -> 9.
In the backward pass, gradients travel in reverse: layer 9 -> 7 -> 5 -> 3 -> 1.

Terminal Output:
```text
layer 1 (      Tanh): mean +0.000010, std 4.205588e-04
layer 3 (      Tanh): mean -0.000003, std 3.991179e-04
layer 5 (      Tanh): mean +0.000003, std 3.743020e-04
layer 7 (      Tanh): mean +0.000015, std 3.290473e-04
layer 9 (      Tanh): mean -0.000014, std 3.054035e-04
```

---

### 1. Symmetrical Bell Curves Centered at 0.0 (No Gradient Collapse)
* All 5 curves are clean bell curves centered directly on `0.0`.
* The standard deviations are all in the exact same order of magnitude:
  `3.05e-4` (layer 9) -> `3.29e-4` (layer 7) -> `3.74e-4` (layer 5) -> `3.99e-4` (layer 3) -> `4.21e-4` (layer 1).
* **What this means:** As the loss gradient backpropagates from the output layer all the way back through
  all 5 hidden layers, the learning signal **neither vanishes to zero nor explodes to infinity**.
  Layer 1 receives just as clear a learning signal as layer 9.

---

### 2. Axes Breakdown:
* **X-axis (Gradient Value):** The value of $\partial L / \partial t$ for each neuron activation
    (ranging from $\approx -0.0015$ to $+0.0015$).
* **Y-axis (Probability Density):** Relative frequency of neurons experiencing that gradient magnitude.
  The tall, symmetrical peaks around 0 show gradients are compact, well-behaved, and free of wild outliers.

---

### Summary:
Just as Diagnostic 1 proved the network has a healthy **forward pass**,
Diagnostic 2 proves the network has an equally healthy **backward pass**.
"""


# --------------------------------------------------------------------------------------------------
# 9. Diagnostic 3: Weights Gradient Distribution & Update:Data Ratio (p.grad)
# --------------------------------------------------------------------------------------------------

"""
AIM OF THIS HISTOGRAM:
1. Check the scale of actual weight updates relative to parameter sizes:
   - Evaluates the update ratio: std(grad) / std(data).
   - If ratio << 1e-5: updates are too small; the network barely learns.
   - If ratio >= 1.0: updates are as large as the weights; gradient steps destroy the initialization.
   - Goldilocks zone (~1e-3 / 0.1% to 1%): weights take steady, non-destructive downhill steps.
2. Verify why the output layer is an outlier:
   - The last layer was scaled down (* 0.1) to prevent confident wrong guesses, making the loss surface steep
     with respect to its weights, so its gradient std is ~20x larger and its grad:data ratio (~2.33) is hundreds of times larger.

Summary in one line:
"Are the weight updates sized properly so the optimizer can train stably without destroying the weights?"
"""

plt.figure(figsize=(20, 4))  # width and height of the plot
legends = []
for i, p in enumerate(parameters):
    t = p.grad
    if p.ndim == 2:
        assert t is not None
        print(
            "weight %10s | mean %+f | std %e | grad:data ratio %e"
            % (
                tuple(p.shape),
                t.detach().mean(),
                t.detach().std(),
                t.detach().std() / p.detach().std(),
            )
        )
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f"{i} {tuple(p.shape)}")
plt.legend(legends)
plt.title("weights gradient distribution")

# Save plot to an image file so it can be viewed in VS Code
output_path = plots_dir / "weights_gradient_distribution.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved weights gradient histogram plot to: {output_path}")
plt.close()


r"""
Diagnostic 3 Analysis:

This plot displays the gradient distributions of the 2D weight matrices (`p.grad` for each linear layer
and the embedding table C) on the last step of the loop (i = 1000).

Terminal Output:
```text
weight   (27, 10) | mean -0.000031 | std 1.37e-03 | grad:data ratio 1.36e-03
weight  (30, 100) | mean -0.000049 | std 1.21e-03 | grad:data ratio 3.87e-03
weight (100, 100) | mean +0.000016 | std 1.10e-03 | grad:data ratio 6.60e-03
weight (100, 100) | mean -0.000010 | std 9.89e-04 | grad:data ratio 5.89e-03
weight (100, 100) | mean -0.000011 | std 8.62e-04 | grad:data ratio 5.16e-03
weight (100, 100) | mean -0.000004 | std 7.39e-04 | grad:data ratio 4.42e-03
weight  (100, 27) | mean -0.000000 | std 2.36e-02 | grad:data ratio 2.33e+00
```

---

### 1. The Big Flat Pink Line: The Last Layer is an Outlier
Look at the pink curve (`11 (100, 27)`, the output layer):
- It is spread out from **-0.14 to +0.15**, completely flattening the plot's horizontal scale.
- Its gradient standard deviation is **`2.36e-2`**, which is **~20 times larger** than all other layers (`~1.0e-3`).
- **Why?**
  Remember our initialization scaling:
  ```python
  layers[-1].weight *= 0.1
  ```
  We intentionally scaled down the weights of the last layer to make the starting predictions less confident.
  Because those weights are tiny, the loss surface is steep with respect to them, so their gradients are naturally much larger.
- Its `grad:data ratio` is **`2.33`**!
  In a single step with a learning rate of 0.1 or 1.0, the gradient update would be larger than the weights themselves.

---

### 2. The Spikes in the Middle: Hidden Layers are Well-Behaved
Now look at all the other layers (parameters 0 through 9: blue, orange, green, red, purple, brown):
- Packed into a sharp needle right around **`0.0`** (spanning roughly -0.005 to +0.005).
- Their gradient standard deviations are in harmony:
  - `30, 100`: `1.21e-3`
  - `100, 100`: `1.10e-3`
  - `100, 100`: `9.89e-4`
  - `100, 100`: `8.62e-4`
  - `100, 100`: `7.39e-4`
- **What this means:** Gradients propagate backward through the 5 hidden layers with only very slight decay.
  There is **no vanishing gradient** and **no exploding gradient**.

---

### 3. The `grad:data ratio` (The "Update Ratio")
This ratio:
$$\text{grad:data ratio} = \frac{\text{std}(grad)}{\text{std}(data)}$$
compares how big the gradient update is relative to the scale of the weights themselves:
- For hidden layers, the ratios are all around **`~1e-3` (0.001 to 0.006)**.
- **Why this is a Goldilocks number:**
  - If the ratio is **`~1e-5` or lower**: Gradients are microscopically small compared to weights; learning will be painfully slow.
  - If the ratio is **`~1.0` or higher**: Gradients are as large as the weights; updates blow weights out of distribution.
  - An update ratio around **`~1e-3` (0.1% to 1%)** is the sweet spot in deep learning where weights take steady, non-destructive downhill steps.

---

### Final Summary:
1. **Hidden layers are in great shape**: Forward activations, backward activation gradients, and weight gradients are all stable across depth with healthy $\sim 10^{-3}$ update ratios.
2. **Output layer dominates the plot scale**: Because we intentionally scaled the last layer weights down (`* 0.1`), its gradients are an order of magnitude wider than the rest, pushing all hidden layers into that central peak.
"""


# --------------------------------------------------------------------------------------------------
# 10. Diagnostic 4: Update-to-Data Ratio over Time (ud)
# --------------------------------------------------------------------------------------------------

"""
AIM OF THIS PLOT:
1. Track learning rate health across training iterations (1,000 steps):
   - Instead of looking only at step 0, we track how the actual update step (lr * grad)
     compares to the weight values (data) over time.
   - Evaluates: log10( (lr * std(grad)) / std(data) ) for each 2D weight matrix.

2. The Reference Black Line at y = -3.0:
   - -3.0 represents 10^(-3) = 0.001 (an update step of ~0.1% to 1% of the weight's magnitude).
   - If lines hover around -3.0: learning rate is healthy and parameter updates are stable.
   - If lines float above -1.0 or 0.0: updates are as large as the weights themselves (lr too high).
   - If lines sink below -5.0: updates are microscopically small (lr too low, network barely learns).

Summary in one line:
"Is our learning rate taking properly sized steps throughout training, or are parameters moving too fast or too slow?"
"""

plt.figure(figsize=(20, 4))
legends = []
for i, p in enumerate(parameters):
    if p.ndim == 2:
        plt.plot([ud[j][i] for j in range(len(ud))])
        legends.append("param %d" % i)
plt.plot([0, len(ud)], [-3, -3], "k")  # these ratios should be ~1e-3, indicate on plot
plt.legend(legends)
plt.title("update-to-data ratio over time")

# Save plot to an image file so it can be viewed in VS Code
output_path = plots_dir / "update_to_data_ratio.png"
plt.savefig(output_path, bbox_inches="tight")
print(f"Saved update-to-data ratio plot to: {output_path}")
plt.close()


r"""
Diagnostic 4 Analysis:

This plot tracks the Update-to-Data ratio on a log10 scale across the first 1,000 steps of training.

---

### 1. Understanding the Axes
* **X-axis (Training Steps):** Steps 0 to 1,000. Shows how updates evolve as the network learns.
* **Y-axis (log10 Ratio):**
  - `-3.0` corresponds to $10^{-3} = 0.001$ ($0.1\%$ update per step).
  - `-2.0` corresponds to $10^{-2} = 0.01$ ($1\%$ update per step).
  - `-4.0` corresponds to $10^{-4} = 0.0001$ ($0.01\%$ update per step).

---

### 2. What to Look For in the Curves
* **Hidden Layers (params 1, 3, 5, 7, 9):**
  All hidden layers cluster comfortably right around the black line at **`-3.0`**.
  This confirms that with `lr = 0.1`, hidden weights are taking safe, steady, non-destructive downhill steps.

* **Output Layer (param 11):**
  Starts noticeably higher at step 0 (above `-1.0`) because its weights were scaled down by `0.1` at initialization,
  causing initial gradients to be steep. As training progresses and the network learns baseline probabilities,
  its curve steadily drops downward toward the other layers.

---

### Summary:
If your curves stay near the **`-3.0`** black line across training, your learning rate is well-tuned.
If all curves drift below `-5.0`, increase your learning rate.
If curves blow up toward `0.0` or higher, decrease your learning rate immediately.
"""


# --------------------------------------------------------------------------------------------------
# 11. Applying batch normalization
# --------------------------------------------------------------------------------------------------
# (continues in part5_batchnorm_deep.py)
