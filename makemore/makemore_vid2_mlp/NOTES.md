# Makemore Video 2 notes

| Notes sections | File |
|---|---|
| 1-2 | `mlp_data.py` |
| 3-7 | `part1_mlp_building_net.py` |
| 8 | `part1_mlp_building_net.py` (first step) and `part2_mlp_train.py` (`backward_and_update`) |
| 9-14 | `part2_mlp_train.py` |
| Original single-file version of the whole lesson | `mlp_complete_lecture.py` |

This folder builds a character-level model that uses several previous characters.

The model takes a short character window and predicts the next character.
This is a multi-layer perceptron, or MLP.

## 1. Build the data set

`mlp_data.py` loads the names and makes character maps:

- `stoi`: character -> number
- `itos`: number -> character
- `.` marks the start and end of a name
- `block_size` is how many previous characters the model sees

The data set in `mlp_data.py` uses `block_size = 5`.

For every name, the code starts with five dots:

```text
.....e
....em
...emm
..emma
.emma.
```

Every row has:

- `X`: the previous characters
- `Y`: the character that comes next

The context window moves one character at a time:

```python
context = context[1:] + [ix]
```

This removes the oldest character and adds the newest character.

## 2. Split the data

The names are shuffled with a fixed random seed.

They are divided into:

- 80% training data
- 10% development or validation data
- 10% test data

Why:

- training data updates the parameters
- development data helps choose settings such as learning rate or hidden size
- test data gives the final check on unseen names

The test data should not be used while choosing the model.

## 3. Character embeddings

A bigram model stored one row of counts for every character.
This MLP does not need one-hot vectors.

Instead, each character gets a small list of numbers called an embedding:

```text
character -> [number, number]
```

`C` is the embedding table.

- each row is one character
- `emb_dim` is 2 in this example
- `C[X]` looks up the embedding for every character in `X`

For a small batch:

```text
X shape: (32, 3)
C[X] shape: (32, 3, 2)
```

Why embeddings:

- one-hot vectors are mostly zeros
- embeddings use fewer numbers
- training can move similar characters closer together

The embedding values start random.
Training adjusts them.

## 4. Flatten the context

One example has several characters.
Each character has `emb_dim` numbers.

With 3 characters and 2 embedding numbers:

```text
3 * 2 = 6 input numbers
```
(part1_mlp_building_net.py uses block_size = 3; training in part2_mlp_train.py uses 5, which gives 5 * 2 = 10 at emb_dim = 2.)

The code flattens the embeddings:

```python
emb.view(-1, input_dim)
```

Before:

```text
(batch_size, block_size, emb_dim)
```

After:

```text
(batch_size, block_size * emb_dim)
```

All context characters are now one row for each example.
This lets the next layer read all of them together.

## 5. Hidden layer

The hidden layer is:

```python
h = torch.tanh(emb.view(-1, input_dim) @ W1 + b1)
```

- `W1` connects the flattened context to the hidden neurons
- `b1` shifts each hidden neuron
- `tanh` adds a non-linear function

The first training file uses 100 hidden neurons.

Why tanh:

- it allows the network to make curved and combined decisions
- it returns values roughly between -1 and 1

Without non-linearity, several linear layers would act like one linear layer.

## 6. Output layer

The hidden values connect to every character in the vocabulary:

```python
logits = h @ W2 + b2
```

The logits are raw scores.
There is one score for every possible next character.

There are three main parameters:

- `C`: character embeddings
- `W1`, `b1`: hidden layer
- `W2`, `b2`: output layer

## 7. Cross entropy loss

The code uses:

```python
F.cross_entropy(logits, Y)
```

This checks the probability given to the correct next character.

Why use negative log probability:

- log of a perfect probability of 1 is 0
- a wrong character with low probability gets a large positive loss
- lower loss means better predictions

Why use the average:

- one wrong example could make the total loss bigger only because there are more examples
- averaging gives the loss per character
- different dataset sizes become easier to compare

`cross_entropy` combines:

1. softmax
2. choosing the correct probability
3. negative log
4. averaging

It is faster and safer than building each temporary tensor by hand.
It also shifts logits so very large values do not overflow during `exp()`.

## 8. Backward pass and update

The training function resets every gradient:

```python
p.grad = None
```

This avoids adding the new gradient to an old one.

It then calls:

```python
loss.backward()
```

The gradient says how one parameter affects the loss.

The parameter is moved opposite to the gradient:

```python
p -= learning_rate * p.grad
```

Why subtract:

- a positive gradient means increasing the parameter increases loss
- subtracting moves it down the loss
- a negative gradient means increasing the parameter decreases loss
- subtracting a negative value moves it upward

## 9. Mini-batches

The training set is large, so the code does not use every row at once.

It chooses random example indices:

```python
ix = torch.randint(0, Xtr.shape[0], (batch_size,))
```

The batch size is 128.

Why mini-batches:

- they use less memory
- they update the model more often
- each estimate of the loss is slightly noisy

The training loop uses a random batch for every step.

## 10. Learning rate search

A learning rate is the size of each parameter update.

The code tests 1000 learning rates from `10^-3` to `10^0`.

It plots:

- x-axis: log learning rate
- y-axis: loss

A learning rate can be:

- too small: loss barely moves
- too large: loss jumps or becomes unstable
- useful: loss falls quickly without exploding

The code chooses a rate near the middle of the stable, falling area.

## 11. Training and learning-rate decay

The full training loop uses:

- 20,000 steps
- learning rate 0.1 for the first 10,000 steps
- learning rate 0.01 after that

Why decay:

- a large learning rate helps the model move quickly
- a small learning rate makes small, careful corrections later

The code resets parameters before real training because the learning-rate search changed the weights.

## 12. Training and development loss

After training, the code measures:

- training loss
- development loss

It uses `torch.no_grad()` because no parameter updates are needed.

The difference helps explain the model:

- both losses high: underfitting
- train loss low, dev loss much higher: overfitting
- both losses low and close: the model generalizes better

Underfitting means the model is too small or too simple.
Overfitting means the model memorizes training names instead of learning general patterns.

## 13. Bigger hidden layer

The code tries 300 hidden neurons instead of 100.

A bigger layer has more capacity.
It can learn more complex patterns.

But a bigger hidden layer did not help much in this example.
The embedding dimension was still only 2.

This suggests the characters were being compressed into a very small 2-number space.

## 14. Embedding plot

The code plots each character using its first embedding number as x and second as y.

Characters used in similar positions may move close together.

The plot is one way to inspect what the network learned.
It does not directly prove which characters are correct or wrong.

## 15. Weight initialization

TODO(user): see the docstring "EXPLANATION OF WEIGHT INITIALIZATION FIX" at the end of part2_mlp_train.py

## 16. Sampling from the model

TODO(user)

## 17. Bigger runs and the learning-rate schedule

TODO(user): emb_dim 15, n_hidden 300, 100,000 steps, 3-stage schedule; see the chronological summary at the end of part2_mlp_train.py

## 18. Train/dev gap

TODO(user)
