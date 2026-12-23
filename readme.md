## Autograd

a tiny autograd engine written from scratch in python.
It was written using andrej karpathy's autograd engine
as the main inspiration.

### Training neural nets

An example is given in ```test.py``` on using this autograd engine
for training a neural network. The file contains a small sample dataset
of 12 points each assigned to 2 classes (0 or 1).
<br/><br/>
<div align="center">
  <h3>Dataset Visualized</h3>
  <img src="assets/example.png" width=400 height=400/>
</div>

A MLP with an input layer
(of 2 neurons), 2 hidden layers (each of 4 neurons) and 1 output layer (1 neuron)
is created with tanh activation on the hidden layers as shown below.
<br/><br/>
```
n = MLP(2 , [4, 4, 1], ["tanh", "tanh", None])
``` 

It is then trained using backpropagation.

```
n.train(xs, y_tar, iterations= 5000, lr= 0.05, show= False)
```

The predicted value for a new sample (forward pass) is then computed and displayed.
```
p = n.predict(x_new)
print("Predicted class = ", p.data)
```

This is a small example, feel free to experiment with it.
### feature

- Automatic differentiation
- Gradient computation
- Backpropagation (custom iteration, learning rate)
- Forward pass and prediction
