# Lunar Lander DQN

For my Deep Learning assignment, I used a Deep Q-Network (DQN) to teach an agent to land a spacecraft in Gymnasium's discrete `LunarLander-v3` environment.

The trained agent successfully landed in **94 out of 100 test flights**, with an average score of **256 points**.

And something I was curious about: **does a high score in Lunar Lander actually translate to a good landing from a passenger's perspective?** I decided to [rate the landings myself](#3-how-was-your-landing)!

## Getting started

You'll need [uv](https://docs.astral.sh/uv/) installed. From the root of the repo, run the following commands.

```sh
uv sync --locked
uv run --locked python tests/check_setup.py
```

The first command sets up the Python 3.13 environment using [`uv.lock`](uv.lock). The second [checks that the simulator, plotting and a small neural network work](tests/check_setup.py) on the CPU (and Apple MPS, if available). No training happens at this stage.

The trained models and checkpoints are stored locally in `models/`, which is excluded from Git.

## 1. What happens if we don't train the agent?

Before training anything, we need something to compare our results to. I used a [random policy](baseline.py) as a baseline, i.e. the agent has a 25% chance of choosing each of the four actions, regardless of what's going on around it.

```sh
uv run --locked baseline.py
```

The script runs 100 episodes and produces a [CSV of the scores](results/random.csv), a [trace of the first episode](results/trace.csv) and a histogram. The environment seeds are 42–141 and the action seeds are 10042–10141, so the results are reproducible. The first row of the trace is the initial observation after reset. Subsequent rows contain the action taken and the resulting observation.

| Metric                      |      Result |
| --------------------------- | ----------: |
| Mean reward                 |     −183.90 |
| Standard deviation (sample) |      104.29 |
| Median reward               |     −155.71 |
| Lowest reward               |     −497.91 |
| Highest reward              |       56.41 |
| Mean episode length         | 90.56 steps |
| Successful landings         |       0/100 |

![Distribution of rewards for 100 random flights, with a mean of −183.90 points](results/random_returns.png)

So, as expected, the random policy is a terrible pilot! All 100 episodes ended with a terminal reward of −100 and none timed out. Even the flight with the highest score wasn't a successful landing.

For this project, a **successful landing** is defined as an episode ending with a +100 terminal reward, according to the rules of the installed version of `LunarLander-v3`.

## 2. Teaching the agent to land

The [DQN](src/model.py) takes the eight values in the observation as inputs and outputs four Q-values, one for each possible action. These represent the estimated discounted future return for taking each action. Unlike the random policy, the [trained agent](src/agent.py) can use these estimates to decide which action to take.

### Network and training

| Parameter              | Value                                              |
| ---------------------- | -------------------------------------------------- |
| Network architecture   | 8 → 128 → 128 → 4 (ReLU in the hidden layers)      |
| Replay buffer capacity | 100,000 transitions                                |
| Batch size             | 64                                                 |
| Training starts        | Step 5,000                                         |
| Training frequency     | Every 4 environment steps                          |
| Optimiser              | Adam                                               |
| Learning rate          | 0.0005                                             |
| Loss function          | Smooth L1                                          |
| Gradient norm clipping | 10                                                 |
| Discount factor (γ)    | 0.99                                               |
| Target network update  | Every 1,000 optimiser updates                      |
| Exploration (ε)        | 1.0 → 0.05, decreasing linearly over 100,000 steps |

Rather than training on each new observation in sequence, the agent stores its experiences in a replay buffer and samples batches from it. The target network provides a more stable estimate of the future return and is periodically updated with the weights from the online network.

The target Q-value is the immediate reward plus the discounted maximum Q-value for the next state, estimated by the target network. For a true terminal transition, there is no future reward, so the target is just the reward received.

### Running the training

Run the [DQN tests](tests/test_dqn.py) to check the network, target calculations, replay buffer and checkpoints.

```sh
uv run python -m tests.test_dqn
```

To train the model, run [`train.py`](train.py).

```sh
uv run python train.py
```

The default training budget is 500,000 environment steps, with training allowed to finish the current episode. If training is interrupted, it can be resumed with `--resume`. Use `--folder models/run2` to start a separate experiment.

### Saving and evaluating the model

The following files are stored in `models/run1/`.

| File           | What's in it?                                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------------------------------ |
| `latest.pt`    | Training state, including the optimiser and replay buffer. Saved at episode boundaries, roughly every 5,000 steps. |
| `best.pth`     | Weights from the checkpoint with the highest mean validation reward.                                               |
| `final.pth`    | Weights at the end of training.                                                                                    |
| `training.csv` | Episode returns, exploration rate and mean episode loss.                                                           |

Approximately every 25,000 steps, the model is evaluated with exploration disabled on ten validation seeds (20000–20009). The best checkpoint is chosen based on its mean score. Both weights files can be loaded into a [`QNetwork`](src/model.py) instance using `load_state_dict()`.

For the final evaluation, I used a separate set of 100 seeds. I set two goals.

- A mean reward of at least 200 points.
- At least 90 successful landings out of 100 flights.

With a mean reward of **256.00** and **94 successful landings**, the agent exceeded both goals.

## 3. How was your landing?

Whenever I fly, just for fun, I like to give the pilot a score out of ten for the landing. Were we straight? Did I get knocked around? Did we bounce?

So when I saw the numbers for Lunar Lander, I started wondering how I'd rate these landings if I were a passenger on my way to my moon vacation!

I'd quite like to arrive upright, somewhere near the middle of the landing pad, with both feet touching down at about the same time. Most importantly, I'd like to arrive without any bumps or bruises! That's why a gentle touchdown gets four whole points.

Before looking at the flight traces, I predicted that there would be a positive correlation between the reward and my passenger rating, but that the highest-scoring flights wouldn't necessarily be my favourites.

I chose four criteria and agreed on the following weights with Codex.

| Criterion            | Points (out of 10) | Measurement                                                         |
| -------------------- | -----------------: | ------------------------------------------------------------------- |
| Gentle touchdown     |                4.0 | Absolute vertical velocity one observation before first contact     |
| Upright orientation  |                2.5 | Absolute angle in degrees at first contact                          |
| Landing precision    |                2.0 | Absolute horizontal offset at first contact                         |
| Simultaneous contact |                1.5 | Absolute difference between the first contact steps of the two legs |

Only successful landings with complete measurements qualify for a passenger rating. These are, obviously, proxies for landing quality in a simulation, not actual measures of passenger comfort. Velocity and horizontal offset are in Gymnasium units.

### The black box

To rate the landings, I needed a little more information than just the final reward. Enter the [flight recorder](black_box.py)!

```sh
uv run python black_box.py
```

By default, the script uses the locally saved model at `models/run1/best.pth`. Use `--weights` and `--folder` to analyse another experiment.

The [flight summaries](results/run1/flights.csv) and [full telemetry (compressed CSV)](results/run1/telemetry.csv.gz) contain the results from 100 flights using seeds 30000–30099, with exploration disabled.

Step 0 is the initial observation, and each subsequent row records the action taken and the resulting observation. Contact steps record the first time each leg touches the ground, even if it subsequently lifts off. Missing events are left blank. The `airborne_again` column counts how many times the lander goes from having at least one foot on the ground to neither foot touching.

The 34,829 recorded steps reproduced the original results of 94 successful landings and a mean reward of 256.00.

Interestingly, the other six flights didn't end in a crash. They all reached the 1,000-step time limit. In every case, both legs had touched the ground at some point, but none had both legs in contact at the final observation. The agent was still issuing thrust commands on 53–59 of the final 100 steps of each of these flights. It looks like it may have been trying to correct its position, although the telemetry alone can't tell us why.

Run the [flight data checks](tests/test_flights.py) to check the saved flight data without needing to load the model.

```sh
uv run python tests/test_flights.py
```

### The passenger rating system

I implemented the two scoring functions in [`src/passenger_rating.py`](src/passenger_rating.py). I used the original flight data to choose the thresholds.

I also decided to give the pilot a little room for imperfection. Nobody's perfect, after all!

| Criterion                | Full points up to | Zero points at or beyond |
| ------------------------ | ----------------: | -----------------------: |
| Vertical speed           |              0.03 |                     0.25 |
| Tilt                     |                1° |                      10° |
| Horizontal offset        |              0.05 |                     0.30 |
| Gap between leg contacts |           2 steps |                 30 steps |

Between these thresholds, the number of points awarded decreases linearly. The four scores are then combined using the weights above, to give a final rating out of ten.

Once the thresholds were fixed, the same trained model was evaluated on another 100 flights using new seeds (31000–31099) to see whether the findings would hold up on fresh data. The results are in [`fresh.csv`](results/run1/fresh.csv).

Run the [rating tests](tests/test_rating.py) and [comparison script](comfort.py) to test the rating functions and reproduce the comparison using both sets of flight data.

```sh
uv run python -m unittest tests.test_rating
uv run python comfort.py
```

### So, does a higher reward mean a better landing?

| Metric                   | [Original flights](results/run1/flights_ratings.csv) | [Fresh flights](results/run1/fresh_ratings.csv) |
| ------------------------ | ---------------------------------------------------: | ----------------------------------------------: |
| Successful landings      |                                               94/100 |                                          96/100 |
| Mean passenger rating    |                                              8.47/10 |                                         8.35/10 |
| Pearson r                |                                               −0.174 |                                          −0.088 |
| Spearman ρ               |                                               −0.258 |                                          −0.276 |
| Flights in both top tens |                                                    0 |                                               0 |

![Passenger rating against episode reward for successful landings in the original and fresh flights](results/run1/comfort.png)

**Well, I was half right!**

In both sets of flights, the ten highest-scoring flights according to Lunar Lander and the ten highest-rated flights according to my passenger rating had **zero flights in common**.

What surprised me was that the positive correlation I expected didn't show up in either set of flights. Both Pearson's and Spearman's coefficients were actually negative, although the relationships were weak. So, among the successful landings, a higher game score wasn't necessarily indicative of a nicer touchdown.

The agent was trained to maximise the game's reward, not to make me comfortable on my hypothetical moon vacation. Obviously, my passenger rating is subjective and we're dealing with a simulation, not an actual moon landing. However, I think this is a nice illustration of how well a model performs according to a numerical metric doesn't necessarily translate to how well it meets our needs in a real-world application. It also highlights the importance of considering what we're actually trying to achieve when deciding how to measure success.

### A word from the passenger seat

**Flight 30004** · 307.58 points · Passenger rating **8.26/10**

This flight got the highest reward in the original set. Watching it swing on the way down, however, I would definitely have been gripping the armrest and would probably have needed a stiff drink at the moon hotel!

**Flight 30000** · 259.03 points · Passenger rating **10/10**

Now **THAT** is a landing! I would also have given this pilot full marks using my usual Earth-based landing rating system.

Both flights were flown by the exact same trained agent. If you'd like to watch the two landings and decide for yourself, put the trained weights in `models/run1/best.pth` and run [`play.py`](play.py).

```sh
uv run python play.py --seed 30004 30000
```

## AI assistance

I used OpenAI Codex throughout this project, both as a coding agent and to help me understand the reinforcement learning concepts behind the implementation.

Codex helped plan the project, set up the dependencies and write the setup check. It implemented and ran the random baseline, implemented the DQN, training pipeline and associated tests, and launched the first training experiment. It also implemented the flight recorder, audit, rating tests, comparison and playback scripts, ran the fresh evaluation, and helped summarise the data.

The idea of evaluating the landings from a passenger's perspective was my own. I came up with the criteria, made my prediction before reviewing the flight data, agreed on the weights and chose the scoring thresholds with Codex's assistance. I implemented the two passenger-rating functions and compared the results with my own impressions of the landings.
