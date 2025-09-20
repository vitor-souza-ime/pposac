# Humanoid RL: PPO vs SAC Comparison

This repository contains the implementation for training and evaluating **Reinforcement Learning** (RL) agents on the `Humanoid-v4` Gymnasium environment, using **PPO** (Proximal Policy Optimization) and **SAC** (Soft Actor-Critic) with **Stable-Baselines3**. The code compares performance in terms of reward, distance traveled, and episode length, generating charts and summary reports.

---

## 📂 Repository Structure

```

pposac/
│
├─ main.py                # Main training and evaluation script
├─ humanoid\_ppo.zip       # Trained PPO model (generated after training)
├─ humanoid\_sac.zip       # Trained SAC model (generated after training)
├─ humanoid\_comparison.png # Comparative results visualization
└─ README.md              # This file

````

---

## ⚙️ Requirements

- Python 3.10 or higher
- [Gymnasium](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/)
- [PyTorch](https://pytorch.org/)
- NumPy
- Matplotlib

Install all dependencies using pip:

```bash
pip install gymnasium stable-baselines3 torch numpy matplotlib
````

> **Note:** This project uses the `Humanoid-v4` environment, which requires [MuJoCo](https://mujoco.org/) or `gymnasium[mujoco]`.

---

## 🚀 How to Run

1. Clone the repository:

```bash
git clone https://github.com/vitor-souza-ime/pposac.git
cd pposac
```

2. Run the main script:

```bash
python main.py
```

The script will:

* Create training and evaluation environments.
* Train PPO and SAC models for the defined `TIMESTEPS`.
* Periodically evaluate the models, storing rewards, distances, and episode lengths.
* Save the trained models (`humanoid_ppo.zip` and `humanoid_sac.zip`).
* Generate comparison charts (`humanoid_comparison.png`) showing rewards, distances, and a summary.

---

## 📊 Experiment Output

After execution, you will get:

* Learning curves of average reward and distance traveled.
* Final comparison between PPO and SAC.
* Visual report and summary of performance metrics.

Example chart:

![Example comparison](humanoid_comparison.png)

---

## 🏆 Results

The script automatically determines:

* The winning algorithm in terms of **final reward**.
* The algorithm that traveled the **longest average distance**.
* Episode duration statistics.

---

## 💾 Model Saving

Models are automatically saved in the root directory:

* `humanoid_ppo.zip` → Trained PPO model.
* `humanoid_sac.zip` → Trained SAC model.

You can later load a model for evaluation or inference:

```python
from stable_baselines3 import PPO, SAC

model_ppo = PPO.load("humanoid_ppo.zip")
model_sac = SAC.load("humanoid_sac.zip")
```

---

## ⚡ Notes

* Training can be time-consuming due to the complexity of the `Humanoid-v4` environment.
* The implemented callback allows monitoring learning progress and additional metrics like distance traveled.
* Adjust `TIMESTEPS` in `main.py` for shorter or longer training sessions.

---

## 🔗 Repository Link

[https://github.com/vitor-souza-ime/pposac](https://github.com/vitor-souza-ime/pposac)

---

## 📝 License

This project is open-source and free for educational and research purposes.
