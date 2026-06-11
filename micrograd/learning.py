# AI
from graphviz import Digraph
import random

def trace(root):
    # builds a set of all nodes and edges in a graph
    nodes, edges = set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    build(root)
    return nodes, edges

def draw_dot(root):
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'})  # LR = left to right

    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        # for any value in the graph, create a rectangular ('record') node for it
        dot.node(
            name=uid,
            label="{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad),
            shape='record'
        )
        if n._op:
            # if this value is a result of some operation, create an op node for it
            dot.node(name=uid + n._op, label=n._op)
            # and connect this node to it
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot


# Me
import math
class Value():
    def __init__(self, data, _children=(), _op="", label = ""):
        self.data = data
        self._prev = set(_children)
        self._op = _op
        self.grad = 0.0
        self._backward = lambda: None
        self.label = label
    def __repr__(self):
        return f"This is var {self.label} with value: {self.data} and gradient: {self.grad}."
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out
    def __radd__(self, other):
        return self + other
    def __neg__(self):
        return self.data*-1
    def __sub__(self, other):
        return self+(-other)
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
    def __rmul__(self, other):
        return self * other
    def tanh(self):
        x = self.data
        t = (math.exp(2*x)-1)/(math.exp(2*x)+1)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1-t**2) * out.grad
        out._backward = _backward
        return out
    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self, ), "exp")
        def _backward():
            self.grad += out.data*out.grad
        out._backward = _backward
        return out
    def __pow__(self, other):
        assert isinstance(other, (int,float)), "Pow Fnct ONLY supports INT / FLOAT"
        out = Value(self.data**other, (self,), f"**{other}")
        def _backward():
            self.grad += other*self.data**(other-1)*out.grad
        out._backward = _backward
        return out
    def __truediv__(self, other):
        out = self * other**-1
        return out
    def backward(self):
        topo = []
        visited = set()
        def built_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    built_topo(child)
                topo.append(v)
        built_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

x1 = Value(3.0, label="x1")
w1 = 1
x2 = Value(1.5, label="x2")
w2 = 1
x3 = Value(2, label="x3")

x1w1 = x1 * w1
x1w1.label = "x1w1"

x2w2 = x2 * w2
x2w2.label = "x2w2"

x1w1x2w2 = x1w1 + x2w2
x1w1x2w2.label = "x1w1+x2w2"

x1w1x2w2x3 = x1w1x2w2 + x3
x1w1x2w2x3.label = "x1w1+x2w2+x3"

out1 = (x1w1x2w2x3).tanh()
out1.label = "out1"

out2 = ((2 * x1w1x2w2x3).exp() - 1) / ((2 * x1w1x2w2x3).exp() + 1)
out2.label = "out2"

out1.backward()
out2.backward()

#print(f"{x1}\n{x2}\n{x3}\n{x1w1}\n{x2w2}\n{x1w1x2w2}\n{x1w1x2w2x3}\n{out1}\n{out2}")
#draw_dot(out2).render('out1_graph', view=True)




class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
    
    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out
    
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i],sz[i+1]) for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

x = [2.0, 3.0, -1.0]
n = MLP(3, [4,4,1])
#print(n(x))
#draw_dot(n(x)).render('out1_graph', view=True)


xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.9, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]
ypred = [n(x) for x in xs]
#print(ypred)
#print("")

#oss_list = [(yout-ygt)**2 for ygt, yout in zip(ys, ypred)]
#print(loss_list)
#print("")
#loss = sum(loss_list)
#print(loss)
#oss.backward()
#print("")

#print(n.layers[0].neurons[0].w[0].grad)
#draw_dot(loss).render('out1_graph', view=True)
#print(f"This network weights which are: {n.parameters()}")

"""
print(f"This is the guessed spread before gradient descent: {ypred}")

#Neural Net Gradient Descent
for k in range(20):
    #Forward Pass
    ypred = [n(x) for x in xs]
    loss = sum([(yout-ygt)**2 for ygt, yout in zip(ys, ypred)])

    #Backward Pass
    for p in n.parameters():
        p.grad = 0
    loss.backward()

    #Apply Sligth nudge down gradient
    for p in n.parameters():
        p.data += -0.05 * p.grad
    
    print(f"Interation {k} with loss: {loss.data}\n")

print(f"This is the guessed spread after gradient descent: {ypred}")
"""

"""
import torch

x1 = torch.tensor([2.0]).double() ; x1.requires_grad=True
w1 = torch.tensor([-3.0]).double() ; w1.requires_grad=True
x2 = torch.tensor([0.0]).double() ; x2.requires_grad=True
w2 = torch.tensor([1.0]).double() ; w2.requires_grad=True
b = torch.tensor([6.88137]).double() ; b.requires_grad=True

n = x1*w1 + x2*w2 + b
o = torch.tanh(n)

print(o.data.item())
o.backward()

print('-----')
print('x2: ', x2.grad.item())
print('w2: ', w2.grad.item())
print('x1: ', x1.grad.item())
print('w1: ', w1.grad.item())
"""