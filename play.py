"""
Watch the trained AI play, print its scores, and save a GIF.

Usage:
    python play.py --weights runs/main/best.weights.h5 --episodes 5 --gif docs/pong.gif
"""
import argparse

import imageio.v2 as imageio
import numpy as np
import tensorflow as tf

from train import Agent, crop_image, make_env


def play(weights, episodes, gif=None, gif_seconds=40, seed=1):
    agent = Agent(possible_actions=[0, 2, 3], starting_mem_len=0, max_mem_len=10, default_epsilon=0.0,
                  learn_rate=1e-4, epsilon_decay_steps=1, target_update_every=1)
    agent.model.load_weights(weights)
    agent.epsilon = 0.0                          # always pick the best action
    env = make_env(render_mode="rgb_array")
    scores, frames = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        stack = [crop_image(obs)] * 4
        score, done = 0, False
        while not done:
            state = np.stack(stack[-4:], axis=2) / 255
            action = agent.get_action(state)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += reward
            stack.append(crop_image(obs))
            if gif and ep == 0 and len(frames) < gif_seconds * 15:
                frames.append(env.render())
        scores.append(score)
        print(f"Game {ep + 1}: AI {int(21 if score > 0 else 21 + score)} - {int(21 if score < 0 else 21 - score)} computer  (score {score:+.0f})")
    print(f"Average score over {episodes} games: {np.mean(scores):+.1f}")
    if gif and frames:
        imageio.mimsave(gif, frames[::2], duration=1 / 15, loop=0)
        print(f"Saved {gif}")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/pong_dqn.weights.h5")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--gif")
    a = p.parse_args()
    play(a.weights, a.episodes, a.gif)
