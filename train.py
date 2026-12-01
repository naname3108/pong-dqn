"""
Paddle-ball (Atari Pong) AI trained with a Deep Q-Network.

CSC 737 project by Anh Doan (Fall 2023), finished in 2026.
The original code is kept in original/csc737-project.py. Every change from it
is marked "FIX" below and explained in README.md.

Usage:
    python train.py --steps 2000000          # train
    python train.py --steps 20000 --quick    # short smoke test
"""
import argparse
import csv
import os
import random
import time
from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.layers import Conv2D, Dense, Flatten, Input
from keras.models import Sequential

gym.register_envs(ale_py)


# Crop the image to remove the score bar and borders, turn it grey and shrink it to 84x84.
# (Unchanged from the original.)
def crop_image(image_frame):
    image_frame = image_frame[30:-12, 5:-4]
    image_frame = np.average(image_frame, axis=2)
    image_frame = cv2.resize(image_frame, (84, 84), interpolation=cv2.INTER_NEAREST)
    return np.array(image_frame, dtype=np.uint8)


# Replay memory: the last N frames, actions, rewards and done flags.
# (Same design as the original; only the size changed.)
class agent_memory():
    def __init__(self, len_max):
        self.len_max = len_max
        self.frames = deque(maxlen=len_max)
        self.actions = deque(maxlen=len_max)
        self.rewards = deque(maxlen=len_max)
        self.done_flags = deque(maxlen=len_max)

    def add_exp_to_memory(self, next_frame, next_reward, next_action, next_terminal):
        self.frames.append(next_frame)
        self.actions.append(next_action)
        self.rewards.append(next_reward)
        self.done_flags.append(next_terminal)


# FIX 1: the new Gymnasium/ALE API, no on-screen window (render_mode='human' made training crawl),
# and the same settings as the old PongDeterministic-v4: skip 4 frames, no random "sticky" actions.
def make_env(render_mode=None):
    return gym.make("ALE/Pong-v5", frameskip=4, repeat_action_probability=0.0, render_mode=render_mode)


def new_round(env, agent):
    frame, _ = env.reset()
    starting_frame = crop_image(env.step(0)[0])
    for _ in range(3):
        agent.agent_memory.add_exp_to_memory(starting_frame, 0, 0, False)


def agent_step(env, agent, score):
    agent.total_timesteps += 1

    # FIX 1: Gymnasium's step() returns 5 values (terminated and truncated instead of done).
    next_frame, next_reward, terminated, truncated, _ = env.step(agent.agent_memory.actions[-1])
    next_terminal = terminated or truncated

    next_frame = crop_image(next_frame)
    new_state = [agent.agent_memory.frames[-3], agent.agent_memory.frames[-2],
                 agent.agent_memory.frames[-1], next_frame]
    new_state = np.moveaxis(new_state, 0, 2) / 255
    next_action = agent.get_action(new_state)

    agent.agent_memory.add_exp_to_memory(next_frame, next_reward, next_action, next_terminal)
    if next_terminal:
        return score + next_reward, True

    # FIX 4: learn every 4 steps instead of every step (the standard DQN setting, 4x faster).
    if len(agent.agent_memory.frames) > agent.starting_mem_len and agent.total_timesteps % 4 == 0:
        agent.learn()
    return score + next_reward, False


def starting_new_episode(env, agent):
    new_round(env, agent)
    score = 0
    while True:
        score, done = agent_step(env, agent, score)
        if done:
            return score


class Agent():
    def __init__(self, possible_actions, starting_mem_len, max_mem_len, default_epsilon, learn_rate,
                 epsilon_decay_steps, target_update_every):
        self.agent_memory = agent_memory(max_mem_len)
        self.possible_actions = possible_actions
        self.epsilon = default_epsilon
        self.epsilon_min = .05
        self.epsilon_decay = (default_epsilon - self.epsilon_min) / epsilon_decay_steps
        # FIX 3: gamma 0.95 -> 0.99. A point in Pong is won or lost ~30-60 steps after the hit that
        # decided it; with 0.95 that reward shrinks to almost nothing before it reaches the hit.
        self.gamma = .99
        self.learn_rate = learn_rate
        self.model = self._build_model()
        # FIX 2: clone_model copies the layers but NOT the weights, so the original target network
        # was random noise. Copy the weights so both networks start the same.
        self.model_target = keras.models.clone_model(self.model)
        self.model_target.set_weights(self.model.get_weights())
        self.target_update_every = target_update_every
        self.total_timesteps = 0
        self.starting_mem_len = starting_mem_len
        self.learns = 0

    # Same CNN as the original (the classic DQN network from DeepMind's 2015 Nature paper).
    def _build_model(self):
        init = keras.initializers.VarianceScaling(scale=2)
        model = Sequential([
            Input((84, 84, 4)),
            Conv2D(32, (8, 8), strides=4, activation='relu', kernel_initializer=init),
            Conv2D(64, (4, 4), strides=2, activation='relu', kernel_initializer=init),
            Conv2D(64, (3, 3), strides=1, activation='relu', kernel_initializer=init),
            Flatten(),
            Dense(512, activation='relu', kernel_initializer=init),
            Dense(len(self.possible_actions), activation='linear'),
        ])
        self.optimizer = keras.optimizers.Adam(self.learn_rate)
        self.loss_fn = keras.losses.Huber()
        return model

    # Epsilon-greedy: random action with probability epsilon, otherwise the best predicted action.
    def get_action(self, state):
        if np.random.rand() < self.epsilon:
            return random.choice(self.possible_actions)
        # FIX 5: add the batch dimension and call the model directly. model.predict() on every
        # single frame is very slow (it is built for big batches).
        q = self._q_values(tf.convert_to_tensor(state[np.newaxis], dtype=tf.float32))
        return self.possible_actions[int(np.argmax(q[0]))]

    @tf.function
    def _q_values(self, states):
        return self.model(states, training=False)

    # FIX 5: one compiled training step: Q-targets from the target network, Huber loss,
    # and a gradient update only on the actions that were actually taken.
    @tf.function
    def _train_step(self, states, actions, rewards, next_states, dones):
        next_q = tf.reduce_max(self.model_target(next_states, training=False), axis=1)
        targets = rewards + (1.0 - dones) * self.gamma * next_q
        with tf.GradientTape() as tape:
            q = self.model(states, training=True)
            q_taken = tf.reduce_sum(q * tf.one_hot(actions, len(self.possible_actions)), axis=1)
            loss = self.loss_fn(targets, q_taken)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    # Skip samples whose 4-frame stack crosses the end of an episode. (Unchanged.)
    def _index_valid(self, index):
        d = self.agent_memory.done_flags
        return not (d[index - 3] or d[index - 2] or d[index - 1] or d[index])

    def learn(self):
        m = self.agent_memory
        states, next_states, actions, rewards, dones = [], [], [], [], []
        while len(states) < 32:
            index = np.random.randint(4, len(m.frames) - 1)
            if self._index_valid(index):
                states.append(np.stack([m.frames[index - 3], m.frames[index - 2], m.frames[index - 1], m.frames[index]], axis=2))
                next_states.append(np.stack([m.frames[index - 2], m.frames[index - 1], m.frames[index], m.frames[index + 1]], axis=2))
                actions.append(self.possible_actions.index(m.actions[index]))
                rewards.append(m.rewards[index + 1])
                dones.append(float(m.done_flags[index + 1]))

        loss = self._train_step(
            tf.convert_to_tensor(np.array(states), dtype=tf.float32) / 255.0,
            tf.convert_to_tensor(actions, dtype=tf.int32),
            tf.convert_to_tensor(rewards, dtype=tf.float32),
            tf.convert_to_tensor(np.array(next_states), dtype=tf.float32) / 255.0,
            tf.convert_to_tensor(dones, dtype=tf.float32))

        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon - self.epsilon_decay * 4)
        self.learns += 1

        # FIX 2: sync the target network every 1,000 updates instead of every 50,000
        # (the original almost never synced it during a 100-episode run).
        if self.learns % self.target_update_every == 0:
            self.model_target.set_weights(self.model.get_weights())
        return float(loss)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000, help="agent steps to train for")
    p.add_argument("--quick", action="store_true", help="small settings for a smoke test")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--resume", help="weights file to continue training from")
    p.add_argument("--start-step", type=int, default=0, help="step count already done (for logging)")
    p.add_argument("--start-episode", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    random.seed(0); np.random.seed(0); tf.random.set_seed(0)
    # FIX 6: memory 750,000 -> 200,000 frames (~1.4 GB instead of ~5 GB), learning starts after
    # 20,000 frames instead of 50,000, and epsilon decays over the first 250,000 steps.
    agent = Agent(possible_actions=[0, 2, 3],           # NOOP, UP (RIGHT), DOWN (LEFT)
                  starting_mem_len=2_000 if args.quick else 20_000,
                  max_mem_len=200_000,
                  default_epsilon=1.0,
                  learn_rate=1e-4,
                  epsilon_decay_steps=20_000 if args.quick else 250_000,
                  target_update_every=1_000)
    env = make_env()
    if args.resume:
        # Continue from saved weights. The replay memory isn't saved, so it refills first,
        # and exploration starts at the minimum because the model already knows the game.
        agent.model.load_weights(args.resume)
        agent.model_target.set_weights(agent.model.get_weights())
        agent.epsilon = agent.epsilon_min
        agent.total_timesteps = args.start_step

    log_path = os.path.join(args.out, "log.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    log = open(log_path, "w" if new_log else "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["episode", "steps", "score", "avg_last_20", "epsilon", "minutes"])
    scores, best_avg, start, episode = deque(maxlen=20), -21.0, time.time(), args.start_episode

    while agent.total_timesteps < args.steps:
        score = starting_new_episode(env, agent)
        episode += 1
        scores.append(score)
        avg = sum(scores) / len(scores)
        minutes = (time.time() - start) / 60
        writer.writerow([episode, agent.total_timesteps, score, round(avg, 2), round(agent.epsilon, 3), round(minutes, 1)])
        log.flush()
        print(f"ep {episode:4d}  steps {agent.total_timesteps:8,d}  score {score:+3.0f}  avg20 {avg:+6.2f}  "
              f"eps {agent.epsilon:.3f}  {minutes:6.1f} min", flush=True)
        agent.model.save_weights(os.path.join(args.out, "latest.weights.h5"))
        if len(scores) == scores.maxlen and avg > best_avg:
            best_avg = avg
            agent.model.save_weights(os.path.join(args.out, "best.weights.h5"))
    log.close()


if __name__ == "__main__":
    main()
