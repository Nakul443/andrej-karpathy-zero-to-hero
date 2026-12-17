"""
PART 7: MLP loss and training
Video: TODO
Builds on: nn.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

from micrograd.engine import Value
from micrograd.nn import MLP

# --------------------------------------------------------------------------------------------------------------------
# 1. Define Multi-Layer Perceptron (MLP) Architecture: 3 Inputs -> [4, 4, 1] Neurons
# --------------------------------------------------------------------------------------------------------------------

x = [
    2.0,
    3.0,
    -1.0,
]
# creates an MLP whose first layer expects 3 inputs, generating 3 random weights and 1 random bias.
n = MLP(3, [4, 4, 1])
# print(n(x))


"""
mlp = MLP(3, [4, 4, 1])
 └─ MLP.__init__
     └─ Layer.__init__  x3
         └─ Neuron.__init__  x(4, 4, 1)
             └─ Value.__init__  for each w and b

out = mlp([2.0, 3.0, -1.0])
 └─ MLP.__call__
     └─ Layer.__call__  x3 (one after another)
         └─ Neuron.__call__  (once per neuron in that layer)
             ├─ Value.__mul__ (per input)
             ├─ Value.__radd__ / __add__ (sum and bias)
             └─ Value.tanh
"""


# --------------------------------------------------------------------------------------------------------------------
# 2. Toy Dataset: Inputs (xs) and Binary Targets (ys)
# --------------------------------------------------------------------------------------------------------------------

"""
taking an example dataset
"""

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]

ys = [1.0, -1.0, -1.0, 1.0]  # desired targets
ypred = [n(x) for x in xs]
print(ypred)

# --------------------------------------------------------------------------------------------------------------------
# 3. Forward Pass & Mean Squared Error Loss Calculation
# --------------------------------------------------------------------------------------------------------------------

"""
the predictions will differ from the targets, so we write a loss function
that measures how wrong the network is. We want to minimise it.

loss = sum of squared errors over all examples
"""

# yout = prediction from the network, ygt = ground truth target (from ys)
loss = sum(
    (
        ((yout[0] if isinstance(yout, list) else yout) - ygt) ** 2
        for ygt, yout in zip(ys, ypred)
    )
)

"""
# loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

explanation:
loss = 0
for ygt, yout in zip(ys, ypred):
    loss = loss + (yout - ygt) ** 2
zip(ys, ypred) pairs each target with its prediction: (1.0, pred1), (-1.0, pred2), and so on.

yout - ygt is the error: how far the prediction is from the target.

** 2 squares it, so the error is never negative and big mistakes count more.

sum(...) adds the 4 squared errors into one number.
"""

print(loss)


"""
now we want to minimise the loss
"""

# It computes the gradient of the loss with respect to every node that was used to calculate it,
# and stores each one in that node’s .grad.
# It does not change any weights. It only fills in .grad.
assert isinstance(loss, Value)
loss.backward()

print(n.layers[0].neurons[0].w[0].grad)
# the sign of this grad tells us the direction: positive means increasing this weight increases the loss, negative means it decreases the loss


# -------------------------------------------------------------------------------------------------------------------------------

"""
implementing gradient descent:

Think of the loss as a hill, and you want to walk down to the bottom (lowest loss).
`p.grad` tells you which way is **uphill** for that weight. So you step the **opposite way**, which is downhill.

**Tiny example with one weight:**

- weight = 5.0, loss = 10, grad = +2.0
- grad is positive, so increasing the weight makes the loss go **up**
- so you decrease it: `5.0 + (-0.01 * 2.0) = 4.98`
- the loss is now slightly lower than 10

If the grad were -2.0 (negative), increasing the weight would lower the loss,
so the same line makes it go **up**: `5.0 + (-0.01 * -2.0) = 5.02`.

The `-` sign always flips the direction so you go downhill.
The `0.01` just keeps the step small, so you don't jump past the bottom.

The loop does this for every weight and bias at once.

"""

# training loop which makes the corrections
# you run this many times manually you will see the loss go lower and lower
# for p in n.parameters():
#     p.data += -0.01 * p.grad


# --------------------------------------------------------------------------------------------------------------------
# 4. Backward Pass & Gradient Descent Training Loop
# --------------------------------------------------------------------------------------------------------------------

for k in range(20):
    # forward pass
    ypred = [n(x) for x in xs]
    loss = Value(0.0)
    for ygt, yout in zip(ys, ypred):
        prediction = yout[0] if isinstance(yout, list) else yout
        loss = loss + (prediction - ygt) ** 2
    # loss = sum((yout - ygt)**2 for ygt, yout in zip(ys,ypred))

    # backward pass
    for p in n.parameters():
        # TODO(user): why grads must be zeroed each step
        p.grad = 0.0

    loss.backward()
    # loss.backward()

    # update
    for p in n.parameters():
        p.data += -0.05 * p.grad

    print(k, loss.data)
    # print(k, loss.data)
