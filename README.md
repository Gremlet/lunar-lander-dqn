# Lunar Lander DQN

The goal is to train a Deep Q-Network to control the discrete Gymnasium LunarLander-v3 environment. This first step verifies the setup.

## Run the setup check

With uv installed, run these commands from the repository root.

```sh
uv sync --locked
uv run --locked python tests/check_setup.py
```

The first command recreates the Python 3.13 environment from uv.lock. The second runs one simulator step, checks plotting, and tests a small neural network on the CPU and on Apple MPS when available. It does not train a model.

Model checkpoints stay local under models/ and are excluded from Git.

## AI assistance

OpenAI Codex helped plan the project, explain reinforcement learning, set up dependencies and write the setup check.
