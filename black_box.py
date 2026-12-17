"""Record greedy LunarLander-v3 flights, including reset and terminal observations."""
import argparse
import csv
import gzip
import math
from pathlib import Path

import gymnasium as gym
import torch

from src.model import QNetwork

FIELDS = "seed step action reward total x y vx vy angle_rad angular_velocity left right terminated truncated".split()


def summarize(rows, outcome):
    left = right = first = None
    air_returns = 0
    for i, row in enumerate(rows):
        if row["left"] and left is None:
            left = i
        if row["right"] and right is None:
            right = i
        if row["left"] or row["right"]:
            if first is None:
                first = i
        elif i and (rows[i-1]["left"] or rows[i-1]["right"]):
            air_returns += 1
    end = rows[-1]
    touch = rows[first] if first is not None else None
    return dict(seed=end["seed"], outcome=outcome, steps=end["step"], score=end["total"],
                left_step=left, right_step=right,
                gap_steps=abs(left-right) if None not in (left, right) else None,
                speed=abs(float(rows[first-1]["vy"])) if first else None,
                tilt_deg=abs(math.degrees(touch["angle_rad"])) if touch else None,
                offset=abs(float(touch["x"])) if touch else None,
                airborne_again=air_returns)


@torch.inference_mode()
def flight(env, model, seed):
    state, _ = env.reset(seed=seed)
    rows = []
    step, total = 0, 0.0
    action = reward = None
    terminated = truncated = False
    while True:
        rows.append(dict(zip(FIELDS, [seed, step, action, reward, total, *state,
                                      terminated, truncated], strict=True)))
        if terminated or truncated:
            break
        action = model(torch.from_numpy(state)).argmax().item()
        state, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        step += 1
    if not terminated:
        outcome = "timeout"
    elif reward == 100:
        outcome = "landed"
    elif env.unwrapped.game_over:
        outcome = "crash"
    else:
        outcome = "out_of_bounds"
    return rows, summarize(rows, outcome)


def record(weights, folder):
    torch.set_num_threads(1)
    model = QNetwork()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    folder.mkdir(exist_ok=True, parents=True)
    summaries = []
    with gym.make("LunarLander-v3") as env, gzip.open(folder / "telemetry.csv.gz", "wt", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for seed in range(30000, 30100):
            rows, summary = flight(env, model, seed)
            writer.writerows(rows)
            summaries.append(summary)
    with (folder / "flights.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("models/run1/best.pth"))
    parser.add_argument("--folder", type=Path, default=Path("results/run1"))
    args = parser.parse_args()
    record(args.weights, args.folder)
