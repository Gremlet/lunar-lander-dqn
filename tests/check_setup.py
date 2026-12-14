"""Check the simulator and a small PyTorch computation without training."""
import gymnasium as gym
import numpy as np
import torch
from matplotlib.figure import Figure

env = gym.make("LunarLander-v3", continuous=False)
try:
    state, _ = env.reset(seed=42)
    assert state.shape == (8,) and env.action_space.n == 4
    next_state, reward, terminated, truncated, _ = env.step(0)
    assert env.observation_space.contains(next_state) and np.isfinite(reward)
    print("Gymnasium", gym.__version__, "8 observations, 4 actions, one step OK")
finally:
    env.close()

Figure().subplots().plot([0, 1])
print("PyTorch", torch.__version__, "MPS available:", torch.backends.mps.is_available())
for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
    layer = torch.nn.Linear(8, 4).to(device)
    values = layer(torch.as_tensor(state, device=device))
    values.square().mean().backward()
    assert torch.isfinite(layer.weight.grad).all().item()
    print(device, "forward and backward pass OK")
