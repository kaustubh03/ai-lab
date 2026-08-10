import numpy as np
data = np.random.rand(1000, 3)

normalized = (data - data.mean(axis=0)) / data.std(axis=0)

row0 = normalized[0]
dot_products = normalized @ row0          # dot product of every row with row0, all at once
norms = np.linalg.norm(normalized, axis=1)  # magnitude of every row
similarities = dot_products / (norms * norms[0])
print( similarities[0])

top5 = np.argsort(similarities)[-6:-1][::-1]
print(top5)
print(similarities[top5])