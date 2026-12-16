from copy import deepcopy
import numpy as np
import torch
from .model import QNetwork


class Replay:
    def __init__(self, capacity=100_000):
        self.data = torch.zeros((capacity, 19))
        self.count = 0

    def add(self, state, action, reward, next_state, terminated):
        row = self.data[self.count % len(self.data)].numpy()
        row[:8], row[8:11], row[11:] = state, (action, reward, terminated), next_state
        self.count += 1

    def sample(self, size):
        batch = self.data[torch.randint(min(self.count, len(self.data)), (size,))]
        return batch[:, :8], batch[:, 8].long(), batch[:, 9], batch[:, 10], batch[:, 11:]


@torch.no_grad()
def targets(network, rewards, terminated, next_states):
    future = network(next_states).amax(dim=1)
    return rewards + 0.99 * (1 - terminated) * future


class Agent:
    def __init__(self):
        self.online = QNetwork()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.0005)
        self.memory = Replay()
        self.updates = 0

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        if epsilon and np.random.random() < epsilon:
            return int(np.random.randint(4))
        return self.online(torch.from_numpy(state)).argmax().item()

    def learn(self):
        states, actions, rewards, terminated, next_states = self.memory.sample(64)
        predicted = self.online(states).gather(1, actions[:, None]).squeeze(1)
        expected = targets(self.target, rewards, terminated, next_states)
        loss = torch.nn.functional.smooth_l1_loss(predicted, expected)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 1000 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
