"""Compare reward and comfort among successful flights only."""
import csv
from pathlib import Path
from statistics import correlation, mean
from matplotlib.figure import Figure
from src.passenger_rating import passenger_rating

ROOT = Path("results/run1")


def compare(ax, name, title):
    with (ROOT / f"{name}.csv").open() as file:
        flights = list(csv.DictReader(file))
    rows = []
    for r in flights:
        if r["outcome"] == "landed":
            rating = passenger_rating(float(r["speed"]), float(r["tilt_deg"]),
                                      float(r["offset"]), int(r["gap_steps"]))
            rows.append((int(r["seed"]), float(r["score"]), rating))
    with (ROOT / f"{name}_ratings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "reward", "comfort"])
        writer.writerows(rows)
    _, rewards, ratings = zip(*rows)
    top = [sorted(rows, key=lambda row: row[i], reverse=True)[:10] for i in (1, 2)]
    print(name, len(rows), mean(ratings), correlation(rewards, ratings),
          correlation(rewards, ratings, method="ranked"), len(set(top[0]) & set(top[1])))
    print(top[0][0], top[1][:2])
    ax.scatter(rewards, ratings, color="#137373", alpha=.65)
    ax.scatter(*top[0][0][1:], color="#bb481b", marker="*", s=150, label="Highest reward")
    ax.set(title=title, xlabel="Episode reward")
    ax.legend(loc="lower right")
    ax.spines[["right","top"]].set_visible(False)


if __name__ == "__main__":
    fig = Figure(figsize=(10, 4), layout="constrained")
    a, b = fig.subplots(1, 2, sharey=True, sharex=True)
    compare(a, "flights", "Original flights")
    compare(b, "fresh", "Fresh flights")
    a.set_ylabel("Passenger rating out of 10")
    fig.suptitle("Successful landings only")
    fig.savefig(ROOT / "comfort.png", dpi=150)
