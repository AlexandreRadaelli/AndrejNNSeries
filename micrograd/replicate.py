import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP

xs, ys = make_moons(n_samples=200, noise=0.2, random_state=42)

#print(f"{x.shape}\n\n{y.shape}")

ygt = ys*2 -1


plt.figure(figsize=(5,5))
plt.scatter(xs[:,0], xs[:,1], c=ys, s=20, cmap='jet')
plt.title("Raw data")


n = MLP(2, [16, 16, 1])

#print(n)
#print("Number of parameters: ", {len(n.parameters())})

yout = [n(x) for x in xs]
print(yout)
print("")
print(ygt)


kmax = 300
for k in range(kmax):
    yout = [n(x) for x in xs]

    #v1
    #loss = sum((youti - ygti)**2 for youti, ygti in zip(yout, ygt)) * (1.0 / len(xs))

    #v2
    #losses = [(1 + -ygti * youti).relu() for youti, ygti in zip(yout, ygt)]
    #data_loss = sum(losses) * (1.0 / len(losses))
    #loss = data_loss

    #v3
    data_loss = sum((1 + -ygti*youti).relu() for youti, ygti in zip(yout, ygt)) * (1.0/len(yout))
    alpha = 1e-4
    reg_loss = alpha * sum((p*p for p in n.parameters()))
    loss = data_loss + reg_loss

    for p in n.parameters():
        p.grad = 0
    loss.backward()
    
    #v3
    learning_rate = 1.0 - 0.99*k/kmax

    for p in n.parameters():
        p.data -= learning_rate * p.grad

    print(f"Interation {k} with loss: {loss.data}")
    


# build a grid covering the data region
h = 0.25
x_min, x_max = xs[:,0].min() - 1, xs[:,0].max() + 1
y_min, y_max = xs[:,1].min() - 1, xs[:,1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# run every grid point through the trained model
grid = np.c_[xx.ravel(), yy.ravel()]
scores = [n([x0, x1]) for x0, x1 in grid]
Z = np.array([s.data > 0 for s in scores])   # True = predicts +1
Z = Z.reshape(xx.shape)

# draw the filled decision regions, then the data on top
plt.figure(figsize=(6, 6))
plt.contourf(xx, yy, Z, cmap='jet', alpha=0.3)
plt.scatter(xs[:,0], xs[:,1], c=ygt, s=20, cmap='jet')
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.title("Model Data")

plt.show()
