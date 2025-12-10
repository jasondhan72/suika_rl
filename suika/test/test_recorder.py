import gymnasium as gym
import suika.suika_env.suika_env as suika_env
import time
import pygame
import numpy as np
import cv2

# Create our training environment - a cart with a pole that needs balancing
env = gym.make("Suika-v0", render_mode="human")

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)

print(f"Starting observation: {observation}")
# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

frames = []
episode_over = False
total_reward = 0
turns = 0

while not episode_over:
    # Choose an action: 0 = push cart left, 1 = push cart right
    action = env.action_space.sample()  # Random action for now - real agents will be smarter!

    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    env.render()
    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    frame = pygame.surfarray.array3d(pygame.display.get_surface())
    frame = np.transpose(frame, (1, 0, 2))  # Convert (width, height, 3)
    frames.append(frame.copy())

    total_reward += reward
    episode_over = terminated or truncated
    if episode_over:
        print(f"""score: {info["score"]}""")

    turns += 1

if frames:
    height, width, _ = frames[0].shape
    out = cv2.VideoWriter(
        "suika_run.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        30,  # fps
        (width, height),
    )
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()

print(f"Episode finished! Total reward: {total_reward}, turns: {turns}")
env.close()