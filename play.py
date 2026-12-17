"""Run the three featured flights, or select one with --seed 30000."""
import argparse
from pathlib import Path
import subprocess

import gymnasium as gym
import pygame
import torch

from black_box import flight
from src.model import QNetwork
from src.passenger_rating import passenger_rating

PLAYLIST = (30004, 30000, 30020)


class Camera(gym.Wrapper):
    """Capture frames alongside the same policy loop used for evaluation."""

    def reset(self, **kwargs):
        self.frames = []
        return super().reset(**kwargs)

    def step(self, action):
        transition = super().step(action)
        self.frames.append(self.env.render())
        return transition


def verdict(s):
    if s["outcome"] != "landed":
        return s["outcome"].upper() + "   /   Unrated"
    values = [s[k] for k in ("speed", "tilt_deg", "offset", "gap_steps")]
    if None in values:
        return "Landed   /   Missing contact"
    return f"Landed   /   Comfort {passenger_rating(*values):.2f} / 10"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=PLAYLIST)
    parser.add_argument("--weights", default="models/run1/best.pth")
    parser.add_argument("--export", type=Path, help="Write MP4s using ffmpeg instead of opening a window")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = QNetwork()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    pygame.font.init()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        screen = pygame.Surface((600, 500))
    else:
        screen = pygame.display.set_mode((600, 500))
        pygame.display.set_caption("Flight recorder | Space: pause   N: next   Esc: quit")
    title = pygame.font.Font(None, 30)
    small = pygame.font.Font(None, 23)
    clock = pygame.time.Clock()
    with Camera(gym.make("LunarLander-v3", render_mode="rgb_array")) as env:
        fps = env.metadata["render_fps"]
        for seed in args.seed:
            rows, summary = flight(env, model, seed)
            result = verdict(summary)
            print(seed, summary["steps"], summary["score"], result, flush=True)
            encoder = None
            if args.export:
                encoder = subprocess.Popen([
                    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", "600x500", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(args.export / f"flight-{seed}.mp4")], stdin=subprocess.PIPE)
            paused = False
            index = 0
            while index < len(env.frames) + 3 * fps:
                if not encoder:
                    events = pygame.event.get()
                    if any(e.type == pygame.QUIT for e in events):
                        return
                    keys = [e.key for e in events if e.type == pygame.KEYDOWN]
                    if pygame.K_ESCAPE in keys:
                        return
                    if pygame.K_n in keys:
                        break
                    if pygame.K_SPACE in keys:
                        paused = not paused
                i = min(index, len(env.frames)-1)
                row = rows[i+1]
                screen.fill("#102035")
                screen.blit(pygame.image.frombuffer(env.frames[i], (600, 400), "RGB"), (0, 50))
                screen.blit(title.render(f"FLIGHT  {seed}", True, "#63e6cb"), (18, 15))
                screen.blit(title.render(f"Reward  {row['total']:.2f}", True, "white"), (385, 15))
                label = ("Coast", "Left engine", "Main engine", "Right engine")[row["action"]]
                if i == len(env.frames)-1:
                    label = result
                elif paused:
                    label = "Paused"
                screen.blit(title.render(label, True, "#63e6cb"), (18, 465))
                status = f"Step {i+1}     Legs  {int(row['left'])} / {int(row['right'])}"
                screen.blit(small.render(status, True, "white"), (405, 467))
                if encoder:
                    encoder.stdin.write(pygame.image.tobytes(screen, "RGB"))
                else:
                    pygame.display.flip()
                    clock.tick(fps)
                index += int(not paused)
            if encoder:
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("Video export failed")


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
