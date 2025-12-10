import suika.suika_env.suika_env as suika_env
import numpy as np
import os
import argparse
from scipy import stats
import numpy as np
import pandas as pd
from suika.suika_env.suika_env import SuikaEnv
import random as rand

NUM_BINS = 16
WIDTH = 6.4
HEIGHT = 9.6

class Body:
    def __init__(self, x, y, r):
        self.x = x
        self.y = y
        self.r = r

fruit_sizes = [
    0.24, 0.32, 0.40, 0.56, 0.64, 0.72, 0.84, 0.96, 1.28, 1.60, 1.92
]

def parse_observation(observation):
    """
    Parses observation (numpy array) into list of Bodies (fruits) 
    """

    parsed = {}
    parsed["bins"] = []
    for i in range(NUM_BINS):
        x = observation[3 * i] * WIDTH
        y = observation[3 * i + 1] * HEIGHT
        r = observation[3 * i + 2] * fruit_sizes[-1]
        if x == -1 or y == -1 or r == -1:
            continue
        bin_body = Body(x, y, r)
        parsed["bins"].append(bin_body)
    
    return parsed

    
def random_decision(obsersation):
    """
    generates random decision
    """
    move = rand.random() * WIDTH
    return move

def heuristic_decision(observation):
    """
    If using heuristic, calculates next drop action based on available merges/locations of larger fruits
    """
    bins = parse_observation(observation)
    if not bins:
        return 0.5

    next = observation(NUM_BINS*3 + 4) * 10
    next_r = fruit_sizes[next]
    if next_r > max(bins, key=lambda b: b.r):
        return min(bins, key=lambda b: b.y).x / WIDTH
    bins = [body for body in bins if body.r >= next_r]

    same_r = []
    for body in bins:
        if body.r == next_r:
            same_r.append(body)
    
    if same_r:
        sorted_same_r = sorted(same_r, key=lambda b: b.y, reverse=True)
        return sorted_same_r[0].x / WIDTH
    
    bins = sorted(bins, key=lambda b: b.r)
    return bins[0].x / WIDTH

def compute_ci(data, confidence=0.95):
    """Return mean, std, and (low, high) 95% CI."""
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    se = std / np.sqrt(len(data))
    margin = stats.t.ppf((1 + confidence) / 2., len(data) - 1) * se
    return mean, std, (mean - margin, mean + margin)

def evaluate(decision_fn, n_eval_episodes=1000, output_csv="eval_results.csv"):
    """
    evaluate model performance over n episodes
    
    :param decision_fn: function for determining decision
    :param n_eval_episodes: number of episodes to evaluate over
    :param output_csv: output filename/location
    """
    env = SuikaEnv(render_mode="none", num_bins=16)

    print(f"Evaluating for {n_eval_episodes} episodes...")
    print(f"Decision function: {decision_fn}")
    rewards, lengths, watermelons, total_scores = [], [], [], []

    for ep in range(n_eval_episodes):
        obs, _ = env.reset()
        done, ep_reward, ep_len = False, 0.0, 0
        made_watermelon = False

        while not done:
            action = decision_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_len += 1
            if info.get("made_watermelon"):
                made_watermelon = True
            total_score = info["total_score"]
            

        rewards.append(ep_reward)
        lengths.append(ep_len)
        watermelons.append(made_watermelon)
        total_scores.append(total_score)


        if (ep + 1) % 100 == 0:
            print(f"  Episode {ep+1}/{n_eval_episodes} done")

    env.close()

    rewards = np.array(rewards)
    lengths = np.array(lengths)
    total_scores = np.array(total_scores)
    wm_rate = np.mean(watermelons)

    mean_r, std_r, ci_r = compute_ci(rewards)
    mean_l, std_l, ci_l = compute_ci(lengths)
    mean_s, std_s, ci_s = compute_ci(total_scores)

    print("\n=== Evaluation Summary ===")
    print(f"Mean Reward: {mean_r:.3f} ± {std_r:.3f}")
    print(f"95% CI for Reward: ({ci_r[0]:.3f}, {ci_r[1]:.3f})")
    print(f"Mean Episode Length: {mean_l:.2f} ± {std_l:.2f}")
    print(f"95% CI for Length: ({ci_l[0]:.2f}, {ci_l[1]:.2f})")
    print(f"Mean Score: {mean_s:.3f} ± {std_s:.3f}")
    print(f"95% CI for Score: ({ci_s[0]:.3f}, {ci_s[1]:.3f})")
    print(f"Watermelon Success Rate: {wm_rate*100:.2f}%")

    # Save results
    df = pd.DataFrame({
        "episode": np.arange(n_eval_episodes),
        "reward": rewards,
        "length": lengths,
        "made_watermelon": watermelons,
        "score": total_scores
    })
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved raw results to: {output_csv}")

    return mean_r, std_r, ci_r, wm_rate



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=str, default="heuristic_results.csv")
    parser.add_argument("--random", type=str, default="False")
    args = parser.parse_args()

    print(args.random)
    if args.random == "True":
        evaluate(random_decision, args.iterations, args.output)
    else:
        evaluate(heuristic_decision, args.iterations, args.output)
