# Open Names File and read into list
words = open('names.txt', 'r').read().splitlines()

"""
b = dict()
for word in words:
    extended_word = ["<S>"] + list(word) + ["<E>"]
    for char1, char2 in zip(extended_word, extended_word[1:]):
        bigram = tuple([char1, char2])
        b[bigram] = b.get(bigram,0) + 1
        #print(char1, char2)
"""
        
#print(b)

import torch
counts = torch.zeros((27,27), dtype=torch.int32)
#print(counts)
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
#print(stoi)
#print(itos)

for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    counts[ix1, ix2] += 1
#print(counts)


"""
import matplotlib.pyplot as plt

plt.figure(figsize=(16,16))
plt.imshow(counts, cmap='Blues')
for i in range(27):
    for j in range(27):
        chstr = itos[i] + itos[j]
        plt.text(j, i, chstr, ha="center", va="bottom", color='gray')
        plt.text(j, i, counts[i, j].item(), ha="center", va="top", color='gray')
plt.axis('off');
"""
#plt.show()


#Normalize the results from the first row in the 27x27 Tensor.
p = counts[0].float()
p = p / p.sum()

#Use manual seed to 'randomly' generate specific instance based on the normalized probability results.
#g = torch.Generator().manual_seed(2147483647)
#ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
#print(itos[ix])

# New P Matrix to retreive data.
P = (counts+1).float()
#Pytorch SUM
#Arg #1 Dimension, Arg #2 Keep Input as Output Dimension or Shrink to 1.
#print(P.sum(0, keepdim=False))
#print(P.sum(1, keepdim=False))
#print(P.sum(0, keepdim=True))
#print(P.sum(1, keepdim=True))


# 27, 27
# 27, 1
# Broadcasts towards the left to
# 27, 27

P /= P.sum(1, keepdim=True)

#print(P[0].sum())

g = torch.Generator().manual_seed(2147483647)
#Generate 5 potential names.
for i in range(5):

  out = []
  ix = 0
  while True:
    p = P[ix]
    #p = counts[ix].float()
    #p = p/p.sum()
    #p = torch.ones(27) / 27.0

    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print(''.join(out))


"""
log_likelyhood = 0.0
n = 0
#for w in words[:3]:
for w in ['andrejq']:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1, ix2]
    logprob = torch.log(prob)
    log_likelyhood += logprob
    n+=1
    print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')

nll = -log_likelyhood

#print(f'{log_likelyhood}')
#print(f'{nll}')
print(f'{nll/n}')
"""

# Now instead of working with probabilities. We're going to train a NN to mimic and maybe best the functionality.
# This will still be a 1 input 1 output system taking a letter and sending back a letter.
"""
import torch.nn.functional as F
xs, ys = [], []

for w in words[:1]:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    #print(ch1,ch2)
    xs.append(ix1)
    ys.append(ix2)
xs = torch.tensor(xs)
ys = torch.tensor(ys)
#print(xs)
#print(ys)
xenc = F.one_hot(xs, num_classes=27).float()
yenc = F.one_hot(ys, num_classes=27).float()
#print(xenc)
#print(yenc)
import matplotlib.pyplot as plt

#plt.imshow(xenc)
#plt.show()

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27), generator=g)
#print((xenc @ W).exp())

logits = xenc @ W
counts = logits.exp()
prob = counts / counts.sum(1, keepdims=True)
#print(prob[0].sum())
"""
"""
nlls = torch.zeros(5)
for i in range(5):
  # Find Item
  x = xs[i].item()
  y = ys[i].item()
  # Match to Prob Map
  p = prob[i,y]
  # Calc log
  logp = torch.log(p)
  # Calc neg log
  nll = -logp
  # Map to zero tensor
  nlls[i] = nll
# Find the avg negative log likelyhood
#print(nlls.mean().item())
"""
xs, ys = [], []
num = 0
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27), generator=g, requires_grad=True)
import torch.nn.functional as F
for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    xs.append(ix1)
    ys.append(ix2)
    num += 1
xs = torch.tensor(xs)
ys = torch.tensor(ys)

for i in range(100):

    # Forward Pass
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    yenc = F.one_hot(ys, num_classes=27).float()
    loss=-(probs[torch.arange(num), ys].log().mean())
    #print(f"Avg LogLoss on {i} is: {loss.item()}")

    # Backwards Pass
    W.grad = None
    loss.backward()

    # Update Pass
    W.data += -(0.75*i) * W.grad

g = torch.Generator().manual_seed(2147483647)

for j in range(5):
  out = []
  ix = 0
  while True:
    xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    p = counts / counts.sum(1, keepdims=True)

    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print("".join(out))