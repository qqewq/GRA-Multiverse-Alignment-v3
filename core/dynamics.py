import torch

def apply_mode(x, mode, step):
    if mode == "static":
        return x
    elif mode == "cyclic":
        return x + 0.1 * torch.sin(torch.tensor(step/10.0))
    elif mode == "chaotic":
        return x + 0.1 * torch.randn_like(x)
    return x
