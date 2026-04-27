import torch
import torch.optim as optim
import matplotlib.pyplot as plt

from core.models import Agent
from core.gra_loss import foam_loss, parent_loss
from core.dynamics import apply_mode

mode = "chaotic"  # change: static / cyclic / chaotic

agents = [Agent() for _ in range(3)]
parent = Agent()

opt_agents = [optim.Adam(a.parameters(), lr=0.01) for a in agents]
opt_parent = optim.Adam(parent.parameters(), lr=0.01)

x = torch.linspace(-1,1,100).unsqueeze(1)

loss_hist = []

for step in range(400):
    x_mod = apply_mode(x, mode, step)

    outputs = [a(x_mod) for a in agents]
    parent_out = parent(x_mod)

    loss = foam_loss(outputs) + 0.5 * parent_loss(outputs, parent_out)

    for opt in opt_agents:
        opt.zero_grad()
    opt_parent.zero_grad()

    loss.backward()

    for opt in opt_agents:
        opt.step()
    opt_parent.step()

    loss_hist.append(loss.item())

plt.figure()
plt.plot(loss_hist)
plt.title(f"Loss ({mode})")
plt.savefig(f"loss_{mode}.png")

plt.figure()
for o in outputs:
    plt.plot(x.detach().numpy(), o.detach().numpy())
plt.plot(x.detach().numpy(), parent_out.detach().numpy(), linestyle="--")
plt.title(f"Alignment ({mode})")
plt.savefig(f"align_{mode}.png")
