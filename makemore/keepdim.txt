# explanation of how keepdim works

## A 5x5 example

Say this is your count table `N`. Rows are the current character, columns are the next character:

```
        c0  c1  c2  c3  c4
row 0 [  1,  2,  3,  4,  5 ]
row 1 [  2,  2,  2,  2,  2 ]
row 2 [  0,  1,  0,  1,  0 ]
row 3 [  5,  5,  0,  0,  0 ]
row 4 [  1,  1,  1,  1,  6 ]
```

## Step 1: add up each row

```
row 0: 1+2+3+4+5 = 15
row 1: 2+2+2+2+2 = 10
row 2: 0+1+0+1+0 = 2
row 3: 5+5+0+0+0 = 10
row 4: 1+1+1+1+6 = 10
```

**Without `keepdim`** (`N.sum(1)`), you get a flat list, shape `[5]`:
```
[15, 10, 2, 10, 10]
```

**With `keepdim=True`** (`N.sum(1, keepdim=True)`), you get a column, shape `[5, 1]`:
```
[[15],
 [10],
 [ 2],
 [10],
 [10]]
```

## Step 2: divide (with `keepdim=True`)

The column shape means "each total belongs to its own row", so PyTorch divides row 0 by 15, row 1 by 10, row 2 by 2, and so on:

```
row 0 [ 0.07, 0.13, 0.20, 0.27, 0.33 ]   sums to 1 ✓
row 1 [ 0.20, 0.20, 0.20, 0.20, 0.20 ]   sums to 1 ✓
row 2 [ 0.00, 0.50, 0.00, 0.50, 0.00 ]   sums to 1 ✓
row 3 [ 0.50, 0.50, 0.00, 0.00, 0.00 ]   sums to 1 ✓
row 4 [ 0.10, 0.10, 0.10, 0.10, 0.60 ]   sums to 1 ✓
```

Every row is now a valid probability distribution.

## Step 2 (wrong): divide without `keepdim`

The flat list `[15, 10, 2, 10, 10]` looks like a **row**, so PyTorch lines it up with the **columns**. Column 0 is divided by 15, column 1 by 10, column 2 by 2, and so on, in every row:

```
row 0: 1/15, 2/10, 3/2,  4/10, 5/10  =  0.07, 0.20, 1.50, 0.40, 0.50   sums to 2.67 ✗
row 1: 2/15, 2/10, 2/2,  2/10, 2/10  =  0.13, 0.20, 1.00, 0.20, 0.20   sums to 1.73 ✗
```

The rows don't sum to 1, and some values are even above 1, which can't be probabilities.
PyTorch gives no error, so you wouldn't notice unless you check.

## In code

```python
N = torch.tensor([[1, 2, 3, 4, 5],
                  [2, 2, 2, 2, 2],
                  [0, 1, 0, 1, 0],
                  [5, 5, 0, 0, 0],
                  [1, 1, 1, 1, 6]], dtype=torch.float32)

print(N.sum(1).shape)                 # torch.Size([5])
print(N.sum(1, keepdim=True).shape)   # torch.Size([5, 1])

P = N / N.sum(1, keepdim=True)
print(P.sum(1))                       # tensor([1., 1., 1., 1., 1.])  ✓
```

## The one-line takeaway

`keepdim=True` makes the totals a **column**, so each total lines up with its own **row**.
Without it, the totals line up with the columns and you divide by the wrong numbers.