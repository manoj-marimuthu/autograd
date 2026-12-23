from autograd.nn import MLP

xs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]
x_new = [0, 0]
y_tar = [0, 1, 1, 0]
n = MLP(2, [4, 1], activation=["tanh", "sigmoid"])
print("training phase...")
n.train(xs, y_tar, iterations=5000, lr =0.05, show=False)
p = n.predict(x_new)
print(p.data)
