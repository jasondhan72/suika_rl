import gymnasium as gym
from suika.suika_env.suika_env import SuikaEnv
import time
import numpy as np

# Create our training environment - a cart with a pole that needs balancing
env = SuikaEnv(render_mode="none", num_bins=16)

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)

# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

start_time = time.time()

iterations = 1000
episode_over = False
rewards = np.zeros(iterations)
scores = np.zeros(iterations)
turns = np.zeros(iterations)
watermelons = np.zeros(iterations)

for i in range(iterations):
    episode_over = False
    num_turns = 0
    total_reward = 0
    final_score = 0
    while not episode_over:
        # Choose an action: 0 = push cart left, 1 = push cart right
        action = env.action_space.sample()  # Random action for now - real agents will be smarter!
        # Take the action and see what happens
        observation, reward, terminated, truncated, info = env.step(action)

        # reward: +1 for each step the pole stays upright
        # terminated: True if pole falls too far (agent failed)
        # truncated: True if we hit the time limit (500 steps)

        total_reward += reward
        episode_over = terminated or truncated
        num_turns += 1
        final_score = info["total_score"]
        watermelon = info["made_watermelon"]



    env.reset()
    rewards[i] = total_reward
    scores[i] = final_score
    turns[i] = num_turns
    watermelons[i] = 1 if watermelon else 0
    print(f"Episode {i+1}/{iterations} finished! Total reward: {total_reward}, score: {final_score}, turns: {num_turns}")

print(f"Average reward over {iterations} episodes: {np.mean(rewards)}, std: {np.std(rewards)}")
print(f"Average score over {iterations} episodes: {np.mean(scores)}, std: {np.std(scores)}")
print(f"Average turns over {iterations} episodes: {np.mean(turns)}, std: {np.std(turns)}")
print(f"Watermelon rate: {np.sum(watermelons)/iterations}")

end_time = time.time()
print(f"Total time for {iterations} episodes: {end_time - start_time} seconds")
env.close()