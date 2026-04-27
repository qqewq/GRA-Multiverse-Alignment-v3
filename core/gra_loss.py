import torch

def foam_loss(outputs):
    loss = 0.0
    n = len(outputs)
    for i in range(n):
        for j in range(i+1, n):
            loss += torch.mean((outputs[i] - outputs[j])**2)
    return loss

def parent_loss(children, parent):
    loss = 0.0
    for c in children:
        loss += torch.mean((c - parent)**2)
    return loss
