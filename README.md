# suika_rl
# Suika RL 🍉  
Reinforcement Learning Agents for the Suika / Watermelon Game

This repository contains a full reinforcement learning framework for training and evaluating agents in a custom Suika (Watermelon) game environment. It includes environment implementations, PPO agents, utilities for rollouts, visualizations, logging, and reproducibility tooling.

---

## 🚀 Features

### 🧠 Reinforcement Learning
- Proximal Policy Optimization (PPO) implementation  
- Support for discrete and continuous action spaces  
- Configurable training parameters  
- Optional rollout storage, batching, and advantage estimators  

### 🎮 Custom Environment
- Custom Suika / Watermelon game environment  
- Python API compatible with Gym-style interfaces  
- Deterministic + stochastic seeds  
- Dense/visual reward options  

### 📊 Visualization & Logging
- Training curves (reward, value loss, KL, entropy, etc.)  
- Episode rollout visualization  
- Support for model checkpoints  
- Automatic evaluation mode  

### 🔧 Engineering
- Modular architecture  
- Pythonic API  
- Batched environments  
- CLI training scripts  

---

## 📁 Project Structure

suika_rl/
│
├── suika/ # Main environment + game logic
│ ├── env/ # Environment implementation
│ ├── agents/ # PPO, policy networks, rollout buffer
│ ├── utils/ # Logging, metrics, helpers
│ └── ...
│
├── scripts/
│ ├── train.py # Main training script
│ ├── evaluate.py # Evaluation script
│ └── visualize.py # Visualization utilities
│
├── models/ # Saved model checkpoints (ignored in .gitignore)
├── results/ # Plots + logs (ignored)
├── README.md
└── requirements.txt

yaml
Copy code

---

## 🛠️ Installation

```bash
git clone https://github.com/jasondhan72/suika_rl.git
cd suika_rl

python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
🏋️ Training an Agent
Use the included training script:

bash
Copy code
python -m suika.agents.learn --timesteps 1_000_000 --model small_bins
Common flags:

Flag	Description
--timesteps	Number of environment steps
--model	Policy architecture preset
--bins	Discretization for action space
--gamma	Discount factor
--seed	RNG seed

🎮 Evaluating a Trained Agent
bash
Copy code
python -m suika.agents.evaluate --model_path models/small_bins_1M.pt
📊 Visualizing Training
If you logged results (e.g., using a CSV logger), you can visualize them:

bash
Copy code
python scripts/visualize.py --log results/run_01/
Generates:

Reward over time

Game score progression

KL divergence

Value and policy loss curves

🧪 Environment Overview
The Suika / Watermelon environment simulates the merging mechanics of the Suika game:

Drop fruits into a container

Matching fruits combine into bigger ones

Reward shaped by merges, score, and avoiding overflow

Episode terminates when the fruit stack reaches the top

Fully deterministic for reproducibility.

📦 Requirements
Python 3.10 or later.

Dependencies are listed in requirements.txt.

Key packages:

NumPy

PyTorch

Matplotlib

tqdm

🤝 Contributing
Pull requests and issue reports are welcome!
Please open an issue before submitting major changes.

📄 License
MIT License — feel free to use this code for academic, research, or commercial purposes.

🌟 Acknowledgments
This project was developed as an exploration of reinforcement learning applied to physics-based puzzle mechanics inspired by the Suika / Watermelon Game.
