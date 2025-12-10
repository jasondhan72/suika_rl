import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from scipy import stats
import argparse
import os

def compute_ci(data, confidence=0.95):
    """Return mean, std, and (low, high) 95% CI."""
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    se = std / np.sqrt(len(data))
    margin = stats.t.ppf((1 + confidence) / 2., len(data) - 1) * se
    return mean, std, (mean - margin, mean + margin)

def evaluate(model_path, env_fn, n_eval_episodes=1000, deterministic=True, output_csv="eval_results.csv"):
    """
    Evaluate a trained PPO model and compute statistics.
    - model_path: path to .zip checkpoint
    - env_fn: callable that returns a fresh environment instance
    - n_eval_episodes: how many episodes to run
    - deterministic: whether to use deterministic policy
    """
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path, device="cpu")
    env = env_fn()

    print(f"Evaluating for {n_eval_episodes} episodes...")
    rewards, lengths, watermelons, total_scores = [], [], [], []

    for ep in range(n_eval_episodes):
        obs, _ = env.reset()
        done, ep_reward, ep_len = False, 0.0, 0
        made_watermelon = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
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
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model .zip file")
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--output", type=str, default="eval_results.csv")
    args = parser.parse_args()

    # === IMPORTANT ===
    # Modify this import to match your environment
    from suika.suika_env.suika_env import SuikaEnv  # change to your actual env constructor
    if args.bins == 8 or args.bins == 16:
        make_env = lambda: SuikaEnv(render_mode="none", num_bins=args.bins, seed=54893)
    else:
        make_env = lambda: SuikaEnv(render_mode="none", obs_mode="bodies", seed=54893)

    # Example: make_env = lambda: SuikaEnv(render_mode=None)

    evaluate(args.model, make_env, n_eval_episodes=args.episodes, output_csv=args.output)