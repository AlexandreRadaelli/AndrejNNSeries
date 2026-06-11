# Neural Net to predict Robot Joint Positions for a 2 link arm. a1 = 10cm a2 = 8cm

a1 = 10
a2 = 8

kmax = 2000 # Number of datapoints created
llmax = 3000 # Number of learning iterations
batch_size = 64 # Version #4 Requires Larger MLP and Learning but I don't want to spend 1 yrs waiting lol.

# Mathematical Ground Truth - Forward Kinematics to build Ground Truth
import math
import random
xs = []
ygt = []
for _ in range(kmax):

    yout1 = random.uniform(-math.pi,math.pi)
    yout2 = random.uniform(0,math.pi)
    ygt.append(tuple([yout1, yout2]))

    link1_x = a1*math.cos(yout1)
    link1_y = a1*math.sin(yout1)
    eoatx   = link1_x + a2*math.cos(yout1 + yout2)
    eoaty   = link1_y + a2*math.sin(yout1 + yout2)
    xs.append(tuple([eoatx, eoaty]))

    # Version #3: Upgrade to using sin/cos and rebuilt using tan. This will prevent wrap-around.
    ygt_cs = [(math.cos(j1), math.sin(j1), math.cos(j2), math.sin(j2)) 
          for (j1, j2) in ygt]

reach = a1 + a2  # 18
xs_norm = [(x/reach, y/reach) for (x, y) in xs]

#print(f"This is the input set: {xs_norm} \n \nThis is the ouput set: {ygt}. \n\n")

import time

time.sleep(5)

# MLP to predict Joint Positions - Neural Net for Inverse Kinematics
from micrograd.engine import Value
from micrograd.nn import Neuron, Layer, MLP
# Version #1 & #2
#n = MLP(2, [16, 16, 2])
# Version #3: 4 Ouputs for the sin/cos and rebuilt with tan.
#n = MLP(2, [16, 16, 4])
# Version #4: Larger Neural Net to Capture the J1 to J2 bond in distance prediction.
n = MLP(2, [32, 32, 32, 4])
for i in range(llmax):
    # Sample a random batch within the set of 3000 points.
    batch_idx = random.sample(range(len(xs_norm)), batch_size)
    batch_x = [xs_norm[j] for j in batch_idx]
    batch_y = [ygt_cs[j] for j in batch_idx]

    # Forward Pass
    # Version #1 - #3
    #yout = [n(x) for x in xs_norm]
    # Version #4
    yout = [n(x) for x in batch_x]

    #print (f"This is the output of the forward pass.\n {yout}")

    # Loss Function
    # Version #1
    #loss = sum(
    #    ((ygt[j][0] - yout[j][0])**2 + (ygt[j][1] - yout[j][1])**2) for j in range(len(yout))
    #)

    # Version #2
    #loss = loss = sum(((ygt[j][0] - yout[j][0])**2 + (ygt[j][1] - yout[j][1])**2)
    #       for j in range(len(yout))) * (1.0 / len(yout))

    # Version #3
    #loss = sum(
    #    sum((ygt_cs[j][k] - yout[j][k])**2 for k in range(4))
    #    for j in range(len(yout))
    #) * (1.0 / len(yout))

    # Version #4
    loss = sum(
        sum((batch_y[j][k] - yout[j][k])**2 for k in range(4))
        for j in range(batch_size)
    ) * (1.0 / batch_size)

    for p in n.parameters():
        p.grad = 0
    loss.backward()

    #learning_rate = 1.0 - 0.99*(i+5)/kmax
    #learning_rate = 0.01
    learning_rate = 0.01 if i < 500 else (0.003 if i < 1500 else 0.001)

    for p in n.parameters():
        p.data -= learning_rate * p.grad
    
    if i % 50 == 0:
        print(f"Interation {i+1} with loss: {loss.data}")


# Display end result
yout = [n(x) for x in xs_norm[:10]]
print("\n" + "="*78)
print(f"{'#':<4}{'Input (x, y)':<22}{'Predicted (j1, j2)':<24}{'Actual (j1, j2)':<22}{'Err':>6}")
print("="*78)

for i in range(10):
    x, y = xs[i]                        
    #j1_pred, j2_pred = yout[i][0].data, yout[i][1].data
    j1_true, j2_true = ygt[i]
    j1_pred = math.atan2(yout[i][1].data, yout[i][0].data)
    j2_pred = math.atan2(yout[i][3].data, yout[i][2].data)
    fk_x = a1*math.cos(j1_pred) + a2*math.cos(j1_pred + j2_pred)
    fk_y = a1*math.sin(j1_pred) + a2*math.sin(j1_pred + j2_pred)
    cart_err = math.sqrt((fk_x - x)**2 + (fk_y - y)**2)
    
    print(f"{i+1:<4}"
          f"({x:6.2f},{y:6.2f})    "
          f"({j1_pred:+6.3f},{j2_pred:+6.3f})    "
          f"({j1_true:+6.3f},{j2_true:+6.3f})   "
          f"{cart_err:5.3f}")

print("="*78)