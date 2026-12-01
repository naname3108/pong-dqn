# Pong AI with a Deep Q-Network

An AI that learns to play Atari Pong from the screen pixels alone, using a **Deep Q-Network (DQN)**: a convolutional neural network trained with reinforcement learning.

![The trained AI (green, right) playing against the built-in computer opponent](docs/pong.gif)

**Result:** after 1.07 million training steps (330 games, about 2.7 hours on a 4-core CPU), the AI **wins every game 21–0** against the built-in opponent (10 out of 10 test games). With the game's random "sticky actions" turned on, which makes it harder, it still wins all 5 test games, by an average of 8 points.

CSC 737 project, Missouri State University, Fall 2023, finished in 2026. Author: **Anh Minh Nhat Doan**.

![Learning curve](docs/learning_curve.png)

## How it works

1. **See the screen.** Each frame is cropped (score bar and borders removed), turned grey and shrunk to 84×84 pixels. The last 4 frames are stacked so the network can tell which way the ball is moving.
2. **Pick a move.** The network outputs a score (a "Q-value") for each action: stay, up and down. The AI usually picks the highest one, but sometimes picks at random so it keeps exploring (epsilon-greedy, from 100% random down to 5%).
3. **Remember.** Every move goes into a replay memory of the last 200,000 frames.
4. **Learn.** Every 4 moves, it samples 32 random memories and trains the network towards *reward + 0.99 × best future Q-value*. That future value comes from a second "target" network that's only updated every 1,000 training steps, which keeps learning stable.

The network is the classic one from DeepMind's 2015 *Nature* DQN paper: 3 convolution layers (32, 64, 64 filters) → 512-unit dense layer → 3 outputs.

## From -17 to 21–0: what I fixed

My 2023 version (kept unchanged in [`original/csc737-project.py`](original/csc737-project.py)) used the right design, but its best game was -17 after about 100 episodes and two days of training. In 2026 I went back, found out why, and fixed it. Every change is marked `FIX` in [`train.py`](train.py):

| # | Problem in the 2023 code | Why it mattered | Fix |
|---|---|---|---|
| 1 | The target network came from `clone_model()` | `clone_model` copies the layers but **not the weights**, so the "future value" came from a random network | Copy the weights with `set_weights()` |
| 2 | Target network synced every 50,000 updates | It was almost never synced during the run, so the AI learned towards a stale or random target | Sync every 1,000 updates |
| 3 | Discount factor gamma = 0.95 | A point is decided 30–60 steps before it's scored; 0.95⁴⁵ ≈ 0.1, so the AI barely felt the reward of a good hit | gamma = 0.99 |
| 4 | Learned on every single step, and drew the game window on screen | Very slow: about 2 days for 100 episodes | Learn every 4 steps, no window |
| 5 | `model.predict()` on every frame | `predict` is built for big batches and is slow for one frame | Call the model directly inside a compiled `tf.function` |
| 6 | 750,000-frame memory, learning started at 50,000 | About 5 GB of RAM, and a long wait before learning started | 200,000 frames (about 1.4 GB), start at 20,000 |
| 7 | Old Gym API (`PongDeterministic-v4`, 4 return values) | Doesn't run on current libraries | Gymnasium + ALE `ALE/Pong-v5` with the same settings: frame skip 4, no sticky actions |

Together these made training about 10 times faster per step, and let it learn at all. The biggest lesson: the scariest bug (#1) didn't crash anything. The code ran for days and just never learned, so check that every part does what you think it does.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py --steps 1100000 --out runs/main        # train (a few hours on a CPU)
python play.py --weights models/pong_dqn.weights.h5   # watch my trained model play 5 games
python play.py --weights models/pong_dqn.weights.h5 --gif docs/pong.gif
```

`train.py` saves the weights after every game (`latest.weights.h5`, and `best.weights.h5` for the best 20-game average) and logs every game to `log.csv`. If training stops, continue with `--resume runs/main/latest.weights.h5 --start-step <steps>`. Mine was interrupted once at 532,000 steps and resumed that way: the replay memory refills first, and exploration restarts at 5%.

## Files

```
train.py                    The fixed DQN (agent, replay memory, training loop)
play.py                     Load a trained model, play games, save a GIF
original/csc737-project.py  The original 2023 code, unchanged
models/pong_dqn.weights.h5  The trained model (6.7 MB)
docs/                       GIF and learning curve
```

## Tech

Python, TensorFlow / Keras, Gymnasium, Arcade Learning Environment, OpenCV, NumPy, Matplotlib.
