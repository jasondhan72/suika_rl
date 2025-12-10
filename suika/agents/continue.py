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


# --- Custom stats callback ---
class InfoStatsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_scores = []
        self.episode_made_watermelon = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                if "total_score" in info:
                    self.episode_scores.append(info["total_score"])
                if "made_watermelon" in info:
                    self.episode_made_watermelon.append(info["made_watermelon"])
        return True
        
    def _on_rollout_end(self):
        if len(self.episode_scores) > 0:
            mean_score = sum(self.episode_scores) / len(self.episode_scores)
            watermelon_rate = sum(self.episode_made_watermelon) / len(self.episode_made_watermelon)
            
            self.logger.record("custom/mean_total_score", mean_score)
            self.logger.record("custom/watermelon_rate", watermelon_rate)

            self.episode_scores.clear()
            self.episode_made_watermelon.clear()


# ================================================================
# ==============  MAIN — CONTINUING TRAINING  ====================
# ================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model .zip file to continue training")
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    args = parser.parse_args()

    # --- Config ---
    EXTRA_TIMESTEPS = args.timesteps
    N_ENVS = 8
    SAVE_FREQ = 500_000
    VIDEO_FREQ = 500_000

    BASE_DIR = os.path.dirname(args.model)
    LOG_DIR = os.path.join(BASE_DIR, "logs_cont")
    SAVE_DIR = os.path.join(BASE_DIR, "checkpoints_cont")
    VIDEO_DIR = os.path.join(BASE_DIR, "videos_cont")

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # --- Environment selection ---
    if args.bins in (8, 16):
        make_env = lambda: SuikaEnv(render_mode="none", num_bins=args.bins)
        make_rec_env = lambda: SuikaEnv(render_mode="rgb_array", num_bins=args.bins)
    else:
        make_env = lambda: SuikaEnv(render_mode="none", obs_mode="bodies")
        make_rec_env = lambda: SuikaEnv(render_mode="rgb_array", obs_mode="bodies")

    env = make_vec_env(make_env, n_envs=N_ENVS, seed=12345)

    print(f"📂 Loading model from: {args.model}")
    model = PPO.load(args.model, env=env, device="cpu")

    for g in model.policy.optimizer.param_groups:
        g['lr'] = lambda progress: 1e-4 * progress
    
    # --- Continue training ---
    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ // N_ENVS,
        save_path=SAVE_DIR,
        name_prefix="ppo_suika"
    )
    video_callback = VideoCallback(VIDEO_FREQ, make_rec_env, VIDEO_DIR)
    info_callback = InfoStatsCallback()

    print(f"🚀 Continuing training for {EXTRA_TIMESTEPS:,} timesteps...")
    model.learn(total_timesteps=EXTRA_TIMESTEPS, callback=[checkpoint_callback, video_callback, info_callback])

    # --- Save final ---
    model.save(os.path.join(SAVE_DIR, "ppo_suika_final"))

    print("🎥 Recording final gameplay video...")
    record_video(model, make_rec_env, video_length=1500, video_path=os.path.join(VIDEO_DIR, "final_run.mp4"))

    print("✅ Training complete.")
    print(f"  Logs:        {LOG_DIR}")
    print(f"  Checkpoints: {SAVE_DIR}")
    print(f"  Videos:      {VIDEO_DIR}")
