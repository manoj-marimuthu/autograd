from autograd.nn import MLP

xs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [2,1],
    [2,3],
    [10, 2],
    [8, 5],
    [9, 7],
    [10, 4],
    [8, 7],
    [10, 3]
]

x_new = [0, 2]
y_tar = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

n = MLP(2, [4, 4, 1], activation=["tanh", "tanh", None])
print("training phase...")
n.train(xs, y_tar, iterations=5000, lr =0.05, show=False)
p = n.predict(x_new)
print("Predicted class =" ,p.data)
