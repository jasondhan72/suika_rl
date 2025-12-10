# %%
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import numpy as np
from matplotlib.ticker import FuncFormatter
import matplotlib.ticker as ticker





# %%

# List all tracked scalars

['custom/mean_episode_reward', 'custom/mean_reward_comp/com', ''
'custom/mean_reward_comp/flatness', 'custom/mean_reward_comp/merges', 
'custom/mean_reward_comp/score_delta', 'custom/mean_reward_comp/total', 
'custom/mean_reward_comp/watermelon', 'custom/mean_reward_comp_pct/com', 
'custom/mean_reward_comp_pct/flatness', 'custom/mean_reward_comp_pct/merges', 
'custom/mean_reward_comp_pct/score_delta', 'custom/mean_reward_comp_pct/total', 
'custom/mean_reward_comp_pct/watermelon', 

'custom/mean_total_score', 
'custom/watermelon_rate', 

'rollout/ep_len_mean', 'rollout/ep_rew_mean', 'time/fps', 

'train/approx_kl', 'train/clip_fraction', 'train/clip_range', 
'train/entropy_loss', 'train/explained_variance', 'train/learning_rate', 
'train/loss', 'train/policy_gradient_loss', 'train/std', 'train/value_loss']

# %%


paths = {
    ### paths for comparison of models
}
category = "custom/mean_total_score"


for label, path in paths.items():
    ea = EventAccumulator(path)
    ea.Reload()
    scalars = ea.Scalars(category)
    steps = [s.step for s in scalars]
    # if label == "No Heuristic":
    #     values = [s.value * 0.1 for s in scalars]
    # else:
    #     values = [s.value for s in scalars]
    values = [s.value for s in scalars]
    smooth_values = savgol_filter(values, window_length=101, polyorder=3)
    plt.plot(steps, smooth_values, label=label)

plt.legend()
plt.xlabel("Timesteps")
plt.ylabel("Episode Mean Total Score")
plt.title("Episode Total Score Comparison")

ax = plt.gca()

# Disable scientific notation
ax.ticklabel_format(style='plain', axis='x')

# Set ticks every 2 million
ax.xaxis.set_major_locator(ticker.MultipleLocator(2_000_000))

# Format ticks as integers (no commas)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x/1_000_000)}M"))


plt.show()


# %%


### visualization for different features contributions to total reward
path = ""
ea = EventAccumulator(path)
ea.Reload()

components = [
    'custom/mean_reward_comp_pct/com',
    'custom/mean_reward_comp_pct/flatness',
    'custom/mean_reward_comp_pct/merges',
    'custom/mean_reward_comp_pct/score_delta',
    'custom/mean_reward_comp_pct/watermelon'
]

df = pd.DataFrame()
for c in components:
    scalars = ea.Scalars(c)
    steps = [s.step for s in scalars]
    values = [s.value for s in scalars]
    smooth_values = savgol_filter(values, window_length=20, polyorder=3)
    df["step"] = steps
    df[c] = smooth_values

labels = ["Center of Mass", "Flatness", "Merges", "Score Delta", "Watermelon"]
colors = [
    (0.2, 0.4, 0.8, 0.4),   # blue-ish
    (0.9, 0.3, 0.3, 0.4),   # red-ish
    (0.3, 0.8, 0.4, 0.4),   # green-ish
    (0.8, 0.7, 0.2, 0.4),   # yellow-ish
    (0.6, 0.3, 0.8, 0.4)    # purple-ish
]

plt.figure(figsize=(5, 6))
for comp, label, color in zip(components, labels, colors):
    plt.plot(df["step"], df[comp], label=label, color=color, linewidth=1.8)

# Add zero-line for negative/positive clarity
plt.axhline(0, color="black", linewidth=1)
plt.ylim(-0.2, 1.0)

formatter = FuncFormatter(lambda y, _: f"{y*100:.0f}%")
plt.gca().yaxis.set_major_formatter(formatter)
ax = plt.gca()

# Disable scientific notation
ax.ticklabel_format(style='plain', axis='x')

# Set ticks every 2 million
ax.xaxis.set_major_locator(ticker.MultipleLocator(2_000_000))

# Format ticks as integers (no commas)
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x/1_000_000)}M"))


plt.title("Reward Component Contributions Over Training (Signed Values)")
plt.xlabel("Timestep")
plt.ylabel("Reward Contribution (%)")

plt.legend(loc="center right", frameon=False)
plt.tight_layout()
plt.show()





# %%
# Grabbing model results (total score and watermelon rates) after evaluation
col8_df = pd.read_csv("../results/small_bins.csv")
col16_df = pd.read_csv("../results/big_bins.csv")
heuristic_df = pd.read_csv("../results/heuristic_results.csv")
random_df = pd.read_csv("../results/random_results.csv")
scores_8col = col8_df["score"]
scores_16col = col16_df["score"]
scores_heuristic = heuristic_df["score"]
scores_random = random_df["score"]

# Watermelon is binary: 1 = made watermelon, 0 = did not
wm_8col = col8_df["made_watermelon"]
wm_16col = col16_df["made_watermelon"]
wm_heuristic = heuristic_df["made_watermelon"]
wm_random = random_df["made_watermelon"]

model_names = ["8-col", "16-col", "heuristic", "random"]

# Put into DataFrames for easy plotting
scores_df = pd.DataFrame({
    "8-col": scores_8col,
    "16-col": scores_16col,
    "heuristic": scores_heuristic,
    "random": scores_random,

})

wm_df = pd.DataFrame({
    "8-col": wm_8col,
    "16-col": wm_16col,
    "heuristic": wm_heuristic,
    "random": wm_random,
})

# %%
# ---------------------------------------------------
# 1. SCORE DISTRIBUTION (Box Plot)
# ---------------------------------------------------
plt.figure(figsize=(10, 6))
plt.boxplot([scores_8col, scores_16col, scores_heuristic, scores_random],
            labels=model_names, showfliers=False)
plt.title("Score Distribution by Model (1000 games) w/ Deterministic Action")
plt.ylabel("Score")
plt.grid(True, axis='y', linestyle='--', alpha=0.6)
plt.show()



# ---------------------------------------------------
# 3. WATERMELON RATE — Bar Chart with CI
# ---------------------------------------------------
wm_rates = wm_df.mean().values          # mean success rate
wm_std = wm_df.std().values             # std deviation
n = len(wm_df)
wm_se = wm_std / np.sqrt(n)             # standard error
ci_95 = wm_se * 1.96                    # 95% confidence interval

plt.figure(figsize=(8, 6))
plt.bar(model_names, wm_rates,
        yerr=ci_95,
        capsize=8,
        alpha=0.8)

plt.title("Watermelon Success Rate (±95% CI) w/ Deterministic Action")
plt.ylabel("Watermelons per Game")
plt.ylim(0, max(wm_rates) + 0.1)
plt.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.show()

# %%
