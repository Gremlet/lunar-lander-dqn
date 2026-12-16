import tempfile
from pathlib import Path
import torch
from train import train
from src.agent import targets, QNetwork, Replay


def test_dqn():
    net = QNetwork()
    states = torch.ones(2, 8)
    assert net(states).shape == (2, 4)
    y = targets(net, torch.tensor([-100., 1.]), torch.tensor([1., 0.]), states)
    assert not y.requires_grad and y[0] == -100
    assert torch.isclose(y[1], 1 + .99 * net(states)[1].max())
    memory = Replay(1)
    for a in [1, 3]:
        memory.add(states[0].numpy(), a, 1, states[1].numpy(), False)
    assert memory.sample(64)[1].eq(3).all()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        train(folder, 5100)
        train(folder, 5500, resume=True)
        data = torch.load(folder / "latest.pt", weights_only=True)
        assert data["step"] >= 5500 and data["updates"] > 0
        net.load_state_dict(torch.load(folder / "best.pth", weights_only=True))


if __name__ == "__main__":
    test_dqn()
