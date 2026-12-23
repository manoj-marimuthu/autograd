from .engine import Value
import random
import math

class Neuron:
  def __init__(self, n_in, activation): # n_in = number of input values
    self.w = [Value(random.uniform(-1,1)) for _ in range(n_in)]
    self.b = Value(0)
    self.activation = activation
  def sigmoid(self, x):
    return x.sigmoid()
  def tanh(self, x):
    return x.tanh()
  def __call__(self, x):
    s = sum((w_i*x_i for w_i,x_i in zip(self.w,x)), self.b)
    if self.activation:
      f = getattr(self, self.activation)
      s = f(s)
    return s
  def param(self):
    return self.w + [self.b]
class Layer:
  def __init__(self, n_in, n_out, activation): # n_in = number of inputs for each neuron, n_out = no of neurons in layer
    self.neurons = [Neuron(n_in, activation) for _ in range(n_out)]
  def __call__(self, x):
     s = [n(x) for n in self.neurons]
     return s[0] if len(s) == 1 else s
  def param(self):
    params = []
    for neuron in self.neurons:
        params.extend(neuron.param())
    return params
class MLP:
  def __init__(self, n_in, n_outs, activation):
    sz = [n_in] + n_outs
    self.layers = [ Layer(sz[i], sz[i+1], activation[i]) for i in range(len(n_outs))]
  def __call__(self, x):
    for layer in self.layers:
      x = layer(x)
    return x
  def params(self):
    params = []
    for layer in self.layers:
      params.extend(layer.param())
    return params
  def zero_grad(self):
    for p in self.params():
      p.grad = 0
  def train(self, x, y_tar, iterations = 100, lr = 0.01, show=True):
    loss = 0
    i = 0
    print("iteration loss")
    for i in range(iterations):
      self.zero_grad()
      # forward pass
      y_pred = [self(sample) for sample in x]
      # calculate loss
      loss = 0
      for y, y_p in zip(y_tar, y_pred):
        loss += (y - y_p) ** 2
      loss /= len(y_tar)
      # backward pass (to update gradients)
      loss.backprop()
      # update parameters
      for p in self.params():
        p.data -= lr * p.grad
      # print loss
      if show:
        print("f{i} {loss.data}")

  def predict(self, x):
      return self(x)
