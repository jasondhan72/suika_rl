import gymnasium as gym
from suika.suika_env.suika_env import SuikaEnv
import time

# Create our training environment - a cart with a pole that needs balancing
env = SuikaEnv(render_mode="human", num_bins=16)

# Reset environment to start a new episode
observation, info = env.reset()
# observation: what the agent can "see" - cart position, velocity, pole angle, etc.
# info: extra debugging information (usually not needed for basic learning)

# Example output: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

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

    total_reward += reward
    episode_over = terminated or truncated
    if episode_over:
        print(f"""score: {info["score"]}""")

    time.sleep(.2) 
    turns += 1

print(f"Episode finished! Total reward: {total_reward}, turns: {turns}")
env.close()