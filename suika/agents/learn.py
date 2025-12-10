import os
import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import VecVideoRecorder
from stable_baselines3.common.vec_env import VecNormalize
import argparse


from suika.suika_env.suika_env import SuikaEnv



# --- Helper to record video ---
def record_video(model, env_fn, video_length=500, video_path="./video.mp4"):
    """Runs the model and records a video of gameplay."""
    # ✅ Wrap in DummyVecEnv to make it compatible
    env = DummyVecEnv([env_fn])
    env = VecVideoRecorder(
        env,
        video_folder=os.path.dirname(video_path),
        record_video_trigger=lambda step: step == 0,
        video_length=video_length,
        name_prefix=os.path.splitext(os.path.basename(video_path))[0]
    )
    obs = env.reset()
    for _ in range(video_length):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(action)
        if dones.any():
            obs = env.reset()
    env.close()


# --- Custom callback for periodic video recording ---
class VideoCallback(BaseCallback):
    def __init__(self, video_freq, env_fn, video_dir, verbose=0):
        super().__init__(verbose)
        self.video_freq = video_freq
        self.env_fn = env_fn
        self.video_dir = video_dir

    def _on_step(self) -> bool:
        if self.num_timesteps % self.video_freq == 0:
            step_milestone = self.num_timesteps // 1000
            video_path = os.path.join(self.video_dir, f"ppo_suika_{step_milestone}k.mp4")
            print(f"🎥 Recording video at {self.num_timesteps} timesteps → {video_path}")
            record_video(self.model, self.env_fn, video_length=500, video_path=video_path)
        return True


class InfoStatsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_scores = []
        self.episode_made_watermelon = []
        self.episode_rewards = []
        # per-component lists of per-episode contributions
        self.component_episode_values = {}
        self._per_env_accum = None


    def _on_step(self) -> bool:
        # make sure per-env accumulators exist (set at training start, but handle gracefully)
        if self._per_env_accum is None:
            try:
                num_envs = getattr(self.model.get_env(), 'num_envs', 1)
            except Exception:
                num_envs = 1
            # initialize per-env accumulators (dicts)
            self._per_env_accum = [ {} for _ in range(num_envs) ]
        for env_idx, info in enumerate(self.locals["infos"]):
            # grabb per-step reward components and accumulate per env
            if "reward_components" in info:
                rc = info["reward_components"]
                # Add components to per-env accumulator (create missing keys)
                for k, v in rc.items():
                    # ignore 'total' in accumulation, we track it separately
                    if k == "total":
                        continue
                    self._per_env_accum[env_idx].setdefault(k, 0.0)
                    self._per_env_accum[env_idx][k] += float(v)
                # also track total
                self._per_env_accum[env_idx].setdefault("total", 0.0)
                self._per_env_accum[env_idx]["total"] += float(rc.get("total", 0.0))

            if "episode" in info:
                # Log immediately
                if "total_score" in info:
                    self.episode_scores.append(info["total_score"])
                if "made_watermelon" in info:
                    self.episode_made_watermelon.append(info["made_watermelon"])
                # capture environment-provided per-episode reward breakdown if present
                # prefer the environment-provided summary; fall back to our accumulator
                episode_rb = info.get("episode_reward_components") or self._per_env_accum[env_idx]
                if episode_rb:
                    # record per-component totals
                    for k, v in episode_rb.items():
                        self.component_episode_values.setdefault(k, []).append(float(v))
                # also capture episode return if available
                if "episode" in info and isinstance(info["episode"], dict) and "r" in info["episode"]:
                    self.episode_rewards.append(info["episode"]["r"])                
                # Flush the logger so it appears right away
        return True
        
    def _on_rollout_end(self):
        if len(self.episode_scores) > 0:
            mean_score = sum(self.episode_scores) / len(self.episode_scores)
            watermelon_rate = sum(self.episode_made_watermelon) / len(self.episode_made_watermelon)
            self.logger.record("custom/mean_total_score", mean_score)
            self.logger.record("custom/watermelon_rate", watermelon_rate)
            # also log mean episode reward (if present)
            if len(self.episode_rewards) > 0:
                mean_episode_reward = sum(self.episode_rewards) / len(self.episode_rewards)
                self.logger.record("custom/mean_episode_reward", mean_episode_reward)

            # log per-component means (absolute and percentages)
            # percent is relative to mean_episode_reward when available
            for comp, vals in self.component_episode_values.items():
                mean_comp = sum(vals) / len(vals)
                self.logger.record(f"custom/mean_reward_comp/{comp}", mean_comp)
                if len(self.episode_rewards) > 0 and mean_episode_reward != 0:
                    pct = mean_comp / mean_episode_reward
                    self.logger.record(f"custom/mean_reward_comp_pct/{comp}", pct)

            # clear episode buffers
            self.episode_scores.clear()
            self.episode_made_watermelon.clear()
            self.episode_rewards.clear()
            self.component_episode_values.clear()
            # reset per-env accumulators too
            if self._per_env_accum is not None:
                for acc in self._per_env_accum:
                    acc.clear()






# --- Checkpoint + Video Callbacks ---



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model .zip file")
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=7000000)
    args = parser.parse_args()

    # --- Config ---
    TOTAL_TIMESTEPS = args.timesteps
    N_ENVS = 8
    SAVE_FREQ = 500_000
    VIDEO_FREQ = 500_000  # record a video every 500k timesteps
    LOG_DIR = "./" + args.model + "/logs"
    SAVE_DIR = "./" + args.model + "/checkpoints"
    VIDEO_DIR = "./" + args.model + "/videos"

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

  # change to your actual env constructor
    make_env = lambda: SuikaEnv(render_mode="none", obs_mode=args.model, num_bins=args.bins)
    make_rec_env = lambda: SuikaEnv(render_mode="rgb_array", obs_mode=args.model, num_bins=args.bins)
    

    env = make_vec_env(make_env, n_envs=N_ENVS, seed=12345)

    # --- PPO Model ---
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        verbose=1,
        tensorboard_log=LOG_DIR,
        learning_rate=lambda progress: 3e-4 * progress,
        n_steps=2048,
        batch_size=512,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,
    )
    

    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ // N_ENVS,  # adjusted for vectorized envs
        save_path=SAVE_DIR,
        name_prefix="ppo_suika"
    )

    video_callback = VideoCallback(VIDEO_FREQ, make_rec_env, VIDEO_DIR)

    info_callback = InfoStatsCallback()

    # --- Train ---
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[checkpoint_callback, video_callback, info_callback])

    # --- Save final model ---
    model.save(os.path.join(SAVE_DIR, "ppo_suika_final"))

    # --- Record final video ---
    print("🎥 Recording final gameplay video...")
    record_video(model, make_rec_env, video_length=1500, video_path=os.path.join(VIDEO_DIR, "final_run.mp4"))

    print("✅ Training complete. Check:")
    print(f"  - Logs: {LOG_DIR}")
    print(f"  - Checkpoints: {SAVE_DIR}")
    print(f"  - Videos: {VIDEO_DIR}")

    