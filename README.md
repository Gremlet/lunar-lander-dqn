# Lunar Lander DQN

The goal is to train a Deep Q-Network to control the discrete Gymnasium LunarLander-v3 environment. The setup check and random baseline are ready.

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

## Random policy baseline

Run `uv run --locked baseline.py` to recreate the [100 scores](results/random.csv), [first episode trace](results/trace.csv) and histogram. Each action has probability 0.25 regardless of the observation. Environment seeds 42–141 and action seeds 10042–10141 make the run reproducible. The trace starts at reset. Each subsequent row contains the action and resulting observation.

Mean undiscounted return was −183.90 points (sample SD 104.29), median −155.71, range −497.91 to +56.41. Episodes averaged 90.56 steps. All 100 ended with a −100 terminal reward, with no timeouts. Even the best episode failed. We count a +100 terminal reward as success under the installed LunarLander-v3 rules.

![Histogram of random policy returns](results/random_returns.png)

Codex wrote and ran the baseline script and summarised the results.

## Train the DQN

Run `uv run python -m tests.test_dqn` for the network, target, replay and checkpoint checks. Start training with `uv run python train.py`. Use `--resume` after an interruption or `--folder models/run2` for a new experiment. The default budget is 500,000 environment steps, finishing the current episode.

The 8–128–128–4 ReLU network estimates one discounted return per action. Training samples 64 transitions from a rolling buffer of 100,000. Starting at step 5,000, every fourth step uses Adam (0.0005), Smooth L1 loss and gradient norm clipping at 10. The target is the observed reward plus 0.99 times the largest target-network estimate at the next state. True terminal transitions use only the reward. The target network copies the online weights every 1,000 updates. Exploration falls linearly from 1 to 0.05 over 100,000 steps.

Under models/run1, latest.pt stores training state including replay and optimiser at episode boundaries roughly every 5,000 steps. training.csv records returns, exploration and mean episode loss. Approximately every 25,000 steps, greedy validation on seeds 20000–20009 selects best.pth by mean score. final.pth stores the last weights. Load either weights file with QNetwork.load_state_dict on an instance. Reserve separate seeds for final evaluation. Proposed goals are a mean of at least 200 and 90% successful landings over 100 held-out episodes.

Codex implemented the DQN, tests and training pipeline and launched the first experiment.
