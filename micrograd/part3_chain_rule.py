"""
PART 3: Calculating derivatives and chain rule
Video: TODO
Builds on: engine.py
New in this part: TODO
Deliberately NOT done (and why): TODO
"""

# in this file we will visualize the computational graph of a Value object,
# and see how back propagation works, and how the gradients are calculated and propagated through the graph

"""
NOTE:
REFER TO THE FILE: micrograd/graph_visualisation.py and the graph as you go through this file,
to understand how the computational graph is built and how the gradients are calculated and propagated through the graph.

"""

# manual code to try and visualize the computational graph of a Value object
# how back propagation works, and how the gradients are calculated and propagated through the graph
from micrograd.engine import Value


# --------------------------------------------------------------------------------------------------------------------
# 1. Forward Pass Computation Graph: L = ((a * b) + c) * f
# --------------------------------------------------------------------------------------------------------------------


# scratch function, the numerical check is not completed here (h is defined but never applied)
# dummy function
def lol():
    h = 0.001
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    e = a * b
    e.label = "e"
    d = e + c
    d.label = "d"
    f = Value(-2.0, label="f")
    L = d * f  # ((a*b) + c) * f
    L.label = "L"  # output of the graph
    L1 = L.data
    L2 = L.data


# --------------------------------------------------------------------------------------------------------------------
# 2. Finite Difference Intuition for Gradients (dL / dX)
# --------------------------------------------------------------------------------------------------------------------

# now if you try to add a small change 'h' to all the inputs individually,
# and see how the output changes,
# you can calculate the gradients of the inputs with respect to the output

"""
so for dL/dd = (L(d+h) - L(d)) / h
and for dL/da = (L(a+h) - L(a)) / h
and for dL/db = (L(b+h) - L(b)) / h
and for dL/dc = (L(c+h) - L(c)) / h
and for dL/df = (L(f+h) - L(f)) / h
"""


# --------------------------------------------------------------------------------------------------------------------
# 3. Chain Rule: Backpropagating to c and e (dL / dc and dL / de)
# --------------------------------------------------------------------------------------------------------------------

# EXERCISE 2: the complex part
# we will try to calculate dL/dc

"""
 
dd / dc = ?

d = c + e
the basic definition: (f(x+h) - f(x)) / h

c = c+h
((c+h) + e) - (c + e)) / h
this will give 1.0

therefore,
dd/dc = 1.0
and
dd/de = 1.0

"""


"""

dL/dc = dL/dd * dd/dc
dL/de = dL/dd * dd/de

We already know:
dL / dd
dd / dc

"""


# --------------------------------------------------------------------------------------------------------------------
# 4. Chain Rule: Backpropagating One Layer Deeper to a and b (dL / da and dL / db)
# --------------------------------------------------------------------------------------------------------------------

# now we're going one layer deeper, and trying to calculate dL/da and dL/db


"""

dL / da = dL / dd * dd / de * de / da
dL / db = dL / dd * dd / de * de / db

"""
