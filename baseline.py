"""Reproduce the random-policy baseline with uv run baseline.py."""
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from matplotlib.figure import Figure

OUT = Path(__file__).parent / "results"
FIELDS = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left", "right"]


def run_episode(env, seed, trace=None):
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed + 10000)
    total = 0.0
    steps = 0
    if trace:
        trace.writerow([0, "", "", total, *state])
    while True:
        action = env.action_space.sample()
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        if trace:
            trace.writerow([steps, action, reward, total, *state])
        if terminated or truncated:
            # LunarLander-v3 sets the final reward to +100 on rest or -100 on failure.
            return [seed, total, steps, terminated, truncated, reward]


def plot(scores):
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    ax.hist(scores, bins=15, color="#187773", edgecolor="white")
    ax.axvline(scores.mean(), color="#a13614", lw=2, label=f"Mean {scores.mean():.1f}")
    ax.set(xlabel="Episode return (points)", ylabel="Episodes")
    ax.set_title("Lunar Lander  /  100 episodes with random actions", loc="left", pad=14)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "random_returns.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    env = gym.make("LunarLander-v3", continuous=False)
    print(env.observation_space, env.action_space, env.spec.max_episode_steps)
    try:
        with (OUT / "trace.csv").open("w", newline="") as file:
            trace = csv.writer(file)
            trace.writerow(["step", "action", "reward", "return", *FIELDS])
            rows = [run_episode(env, seed, trace if seed == 42 else None)
                    for seed in range(42, 142)]
    finally:
        env.close()
    with (OUT / "random.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "return", "steps", "terminated", "truncated", "last_reward"])
        writer.writerows(rows)
    scores = np.array([row[1] for row in rows])
    print("Mean, sample SD, median, min, max:", scores.mean(), scores.std(ddof=1),
          np.median(scores), scores.min(), scores.max())
    print("Mean length:", np.mean([row[2] for row in rows]))
    print("Successes:", sum(row[3] and row[5] == 100 for row in rows))
    plot(scores)


if __name__ == "__main__":
    main()
