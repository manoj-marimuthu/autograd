import math
import random

class Value:
  def __init__(self, data, children=(), label=''):
    self.data = data
    self.label = label
    self.grad = 0.0
    self.op = ''
    self.prev = set(children)
    self._backprop = lambda: None
  def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other) # assuming int/float
    out = Value(self.data + other.data, (self, other))
    out.op = '+'
    def _backward():
      self.grad +=  out.grad
      other.grad += out.grad
    out._backprop = _backward
    return out
  def __rmul__(self, other):
    return self * other
  def __radd__(self, other):
    return self + other
  def __neg__(self):
    return -1 * self
  def __sub__(self, other):
    return self + (-other)
  def __rsub__(self, other):
    return other + -self
  def __pow__(self, other):
    assert isinstance(other, (int, float)) # expecting only float, int for now
    out = Value(self.data ** other, (self,))
    def _backward():
      self.grad += other * (self.data ** (other - 1)) * out.grad
    out._backprop = _backward
    return out
  def __truediv__(self, other):
    return self * (other ** -1)
  def __rtruediv__(self, other):
    return other * (self ** -1)
  def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other) # assuming int/float
    out = Value(self.data * other.data, (self, other))
    out.op = '*'
    def _backward():
      self.grad += other.data * out.grad
      other.grad += self.data * out.grad
    out._backprop = _backward
    return out
  def _sigmoid(self, x):
    t = 1/(1 + math.exp(-x))
    return t
  def sigmoid(self):
    t = self._sigmoid(self.data)
    out = Value(t, (self,))
    def _backward():
      self.grad += t * (1 - t) * out.grad
    out._backprop = _backward
    return out
  def _tanh(self, x):
    t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
    return t
  def tanh(self):
    t = self._tanh(self.data)
    out = Value(t, (self,))
    def _backward():
      self.grad += (1 - t**2) * out.grad
    out._backprop = _backward
    return out
  def backprop(self):
    # topological sort
    visited = set()
    nodes = []
    def topo(node):
      for child in node.prev:
        if child not in visited:
          visited.add(child)
          topo(child)
      nodes.append(node)
    topo(self)
    self.grad = 1.0
    for node in reversed(nodes):
      node._backprop()

