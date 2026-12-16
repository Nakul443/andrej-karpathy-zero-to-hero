"""
PART 5: Automating backpropagation
Video: https://youtu.be/VMj-3S1tku0?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&t=4703
Builds on: part4_manual_backprop.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

from pathlib import Path

from micrograd.engine import Value
from micrograd.graph_visualisation import draw_dot

# --------------------------------------------------------------------------------------------------------------------
# 1. Inputs and Weights (Single Neuron Setup)
# --------------------------------------------------------------------------------------------------------------------

x1 = Value(2.0, label="x1")
x2 = Value(0.0, label="x2")
w1 = Value(-3.0, label="w1")
w2 = Value(1.0, label="w2")
# TODO(user): why b changed from 6.7 (part 4)
b = Value(6.8813735870195432, label="b")

# --------------------------------------------------------------------------------------------------------------------
# 2. Forward Pass: Decomposing Tanh into Elementary Operations
# --------------------------------------------------------------------------------------------------------------------

x1w1 = x1 * w1
x1w1.label = "x1*w1"
x2w2 = x2 * w2
x2w2.label = "x2*w2"
x1w1x2w2 = x1w1 + x2w2
x1w1x2w2.label = "x1*w1 + x2*w2"
n = x1w1x2w2 + b
n.label = "n"

# Breaking down tanh:
# tanh(n) = (e^(2n) - 1) / (e^(2n) + 1)
# Note: parentheses around (e + 1) are required so division happens across the whole denominator
e = (2 * n).exp()
e.label = "e"
o = (e - 1) / (e + 1)
o.label = "o"

# --------------------------------------------------------------------------------------------------------------------
# 3. Automated Backward Pass via Topological Sort (o.backward())
# --------------------------------------------------------------------------------------------------------------------

o.backward()

# --------------------------------------------------------------------------------------------------------------------
# 4. Render Computation Graph with Computed Gradients
# --------------------------------------------------------------------------------------------------------------------

output_path = Path(__file__).parent / "graph"
draw_dot(o, format="svg", rankdir="LR").render(str(output_path), view=True)
