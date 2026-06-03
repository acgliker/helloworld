import numpy as np
with open('/Users/orange/Documents/git study 2/test.txt') as f:
    a = np.loadtxt(f)
print(a)
print(type(a))