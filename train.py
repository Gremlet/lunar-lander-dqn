import argparse
import csv
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from src.agent import Agent


def save(obj, path):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def evaluate(agent, seeds):
    env = gym.make("LunarLander-v3")
    scores, wins = [], 0
    try:
        for seed in seeds:
            state, _ = env.reset(seed=seed)
            score = 0
            while True:
                state, reward, terminated, truncated, _ = env.step(agent.act(state))
                score += reward
                if terminated or truncated:
                    scores.append(score)
                    wins += int(terminated and reward == 100)
                    break
    finally:
        env.close()
    return float(np.mean(scores)), wins / len(scores)


def train(folder, budget, resume=False):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    np.random.seed(7)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "latest.pt"
    agent = Agent()
    step = episode = last_save = last_eval = 0
    best = -float("inf")
    history = []
    if resume:
        data = torch.load(checkpoint, weights_only=True)
        for key in ("online", "target", "optimizer"):
            getattr(agent, key).load_state_dict(data[key])
        agent.memory.data = data["buffer"]
        agent.memory.count = step = last_save = data["step"]
        agent.updates = data["updates"]
        history, best, last_eval = data["history"], data["best"], data["last_eval"]
        episode = len(history)
        torch.set_rng_state(data["rng"])
    elif any(folder.iterdir()):
        raise FileExistsError("Use --resume or choose a fresh --folder")
    env = gym.make("LunarLander-v3")
    try:
        while step < budget:
            # Fresh independent seeds make episode-boundary restarts reproducible.
            seed = 100000 + episode
            np.random.seed(seed)
            state, _ = env.reset(seed=seed)
            score, losses = 0.0, []
            while True:
                epsilon = max(0.05, 1 - 0.95 * step / 100000)
                action = agent.act(state, epsilon)
                nxt, reward, terminated, truncated, _ = env.step(action)
                agent.memory.add(state, action, reward, nxt, terminated)
                step += 1
                score += reward
                state = nxt
                if step >= 5000 and step % 4 == 0:
                    losses.append(agent.learn())
                if terminated or truncated:
                    break
            episode += 1
            validation = rate = ""
            if step - last_eval >= 25000 or step >= budget:
                validation, rate = evaluate(agent, range(20000, 20010))
                last_eval = step
                print(f"{step=} validation={validation:.2f} success={rate:.0%}", flush=True)
                if validation > best:
                    best = validation
                    save(agent.online.state_dict(), folder / "best.pth")
            history.append([episode, step, float(score), epsilon,
                            float(np.mean(losses)) if losses else "", validation, rate])
            if step - last_save >= 5000 or step == last_eval:
                last_save = step
                save(dict(online=agent.online.state_dict(), target=agent.target.state_dict(),
                          optimizer=agent.optimizer.state_dict(), buffer=agent.memory.data,
                          step=step, updates=agent.updates, rng=torch.get_rng_state(),
                          history=history, best=best, last_eval=last_eval), checkpoint)
                with (folder / "training.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(["episode", "step", "return", "epsilon", "loss",
                                     "validation_mean", "validation_success"])
                    writer.writerows(history)
                print(f"{step=} {episode=} updates={agent.updates} "
                      f"mean50={np.mean([r[2] for r in history[-50:]]):.1f}", flush=True)
        save(agent.online.state_dict(), folder / "final.pth")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--folder", type=Path, default=Path("models/run1"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.folder, args.steps, args.resume)
