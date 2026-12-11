# Makemore Video 1 notes

| Notes sections | File |
|---|---|
| 1-2 | `part1_bigram_counts_and_sampling.py` |
| 3 | `part2_nll_loss.py` |
| 4-8 | `part3_nn_bigram.py` |

This folder builds a character-level bigram model, then learns the same kind of model with a neural network.

A bigram is a pair of characters. The model uses the current character to predict the next one.

## 1. Count character pairs

`part1_bigram_counts_and_sampling.py` starts by loading the names.

- Each name gets `.` at the start and end.
- The first `.` teaches the model how names start; the last teaches it when to stop.
- For example, `emma` becomes `.emma.`
- Neighbouring characters make pairs: `.e`, `em`, `mm`, `ma`, `a.`
- The code counts how often each pair appears.

The character maps convert between characters and numbers:

- `stoi`: character to number
- `itos`: number to character
- `.` has index 0 and marks both the start and end of a name.
- The maps let tensors use numbers while the code can still display characters.

The count matrix `N` uses:

- rows for the current character
- columns for the next character
- each cell for the number of times that pair appears

Keeping counts in a matrix makes it easy to look up all next-character counts for one current character.

## 2. Turn counts into probabilities and sample names

Each row of `N` is converted to probabilities by dividing by its row total.
The row then gives the chances of each next character, given the current one.
We divide by the row total so the probabilities for that current character add up to 1.

To generate a name:

1. Start at `.`.
2. Sample a next character from the current row.
3. Use that character's row to sample again.
4. Stop when `.` is sampled.

`torch.multinomial` samples using the probabilities. More likely characters are picked more often.
The fixed random seed makes the samples repeat across runs.

This model only looks at one previous character, so the generated names can still look unnatural.
It cannot use longer patterns, such as the two characters before the next character.

For why keepdim=True is needed when normalizing rows, see keepdim_explained.md.

## 3. Measure the count model

`part2_nll_loss.py` uses the counts to make a probability matrix `P`.

It adds 1 to every count before normalizing:

```python
P = (N + 1).float()
P /= P.sum(1, keepdim=True)
```

This is smoothing. It prevents any bigram from having probability 0, so its log probability is not `-inf`.
More added counts make the probabilities more even.

To measure the model on real names:

- look up the probability assigned to each real bigram
- take the log of each probability
- add the log probabilities to get log-likelihood
- negate it to get negative log-likelihood (NLL)
- average the NLL over the bigrams

Why use the log:

- The likelihood of a whole name is the product of its bigram probabilities.
- Products of many small probabilities become extremely small.
- Log turns the product into a sum: `log(a * b) = log(a) + log(b)`.
- Log also keeps the same model ranking: higher likelihood still means higher log-likelihood.

Why use the negative sign:

- Probabilities are at most 1, so their logs are 0 or negative.
- A good model has log-likelihood close to 0; a bad model has a smaller, more negative value.
- Training is set up to minimize a loss, so we negate log-likelihood. Now lower NLL means a better model.

Why take the average:

- A sum gets larger when there are more bigrams, even if the model quality is unchanged.
- Dividing by the number of bigrams gives the average loss per bigram.
- This makes results easier to compare across datasets of different sizes.

## 4. Build training examples for a neural network

`part3_nn_bigram.py` keeps every bigram as a training example:

- `xs` stores the current character's index
- `ys` stores the correct next character's index

For `.emma.`:

```text
xs: current characters
ys: next characters
```

Each position in `xs` and `ys` is one example.

The model uses one-hot encoding for `xs`. A one-hot vector has all zeros except a 1 at the current character's index.
This represents a character without implying that one character is numerically larger than another.
It also lets matrix multiplication select the weights for the current character.

## 5. Neural network forward pass

The weight matrix `W` has 27 rows and 27 columns:

- one row for each current character
- one column for each possible next character

The weights start with random values. Training will change them.

The forward pass is:

```text
one-hot input -> logits -> exp(logits) -> probabilities
```

- `logits` are raw scores, not probabilities.
- Because the input is one-hot, `xenc @ W` selects the weight row for that input character.
- `exp()` makes scores positive.
- Dividing each row by its sum makes it a probability distribution.

This last operation is softmax. It turns any row of scores into probabilities that add up to 1.

## 6. Neural network loss

For each example, the model gives probabilities for all possible next characters.
The loss uses the probability assigned to the correct next character.

It takes the negative log of that probability, then averages over the examples:

```python
loss = -probs[torch.arange(num_examples), ys].log().mean()
```

Giving the correct character a higher probability lowers the loss.
Taking the log makes very small probabilities count as a large penalty. The minus sign makes that penalty positive, and the average gives one score for the whole dataset.

It means the loss gets **much bigger** when the model gives the correct answer a very low probability, instead of growing slowly.

### Two bad predictions

Say the correct next character is `m`, and two models predict:

- **Model A** gives `m` a probability of **0.05** (5%): bad.
- **Model B** gives `m` a probability of **0.001** (0.1%): much worse. It was almost sure `m` was wrong.

**Without log**, the "badness" would be 1 minus the probability:

```
Model A: 1 - 0.05  = 0.95
Model B: 1 - 0.001 = 0.999
```

These look almost the same, even though B was far more wrong.

**With log**, the penalty is `-log(probability)`:

```
Model A: -log(0.05)  = 3.0
Model B: -log(0.001) = 6.9
```

B's penalty is more than double A's, which matches how much worse B really is.

### The pattern

As the probability given to the correct answer gets closer to 0, the penalty grows faster and faster:

```
p = 0.9    → penalty 0.1
p = 0.5    → penalty 0.7
p = 0.1    → penalty 2.3
p = 0.01   → penalty 4.6
p = 0.001  → penalty 6.9
p → 0     → penalty → infinity
```

### Why that is useful

During training, the model gets pushed hardest on the examples where it is confidently wrong. A gentle penalty would let it ignore them. A steep one forces it to fix them first.

In short, a small mistake gets a small penalty and a huge mistake gets a huge penalty. That is also why a probability of exactly 0 breaks the loss: the penalty becomes infinite.

## 7. Train the neural model

PyTorch tracks operations on `W` because it was created with `requires_grad=True`.

Each training step:

1. Calculates probabilities in a forward pass.
2. Calculates average NLL.
3. Clears the old gradient with `W.grad = None`, because PyTorch adds new gradients to existing ones.
4. Calls `loss.backward()` to calculate how each weight affects the loss.
5. Updates `W` opposite to the gradient, because the gradient points toward higher loss.

The training loss also includes:

```python
0.01 * (W**2).mean()
```

This regularization term discourages weights from becoming too large and keeps the probabilities more even.
It helps avoid overly strong scores for a few characters.

## 8. Generate names from the neural model

After training, the code starts from index 0 (`.`), predicts the next-character probabilities, and samples a character.
It repeats until it samples `.` again.

The count model stores probabilities in a table.
The neural model learns weights that produce those probabilities.