import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
import time
import os

ENV_ID = "Humanoid-v4"
TIMESTEPS = 1000000  # Aumentado para ver melhor aprendizado

# Callback simplificado e robusto
class LearningCurveLogger(BaseCallback):
    def __init__(self, eval_env, eval_freq=2000, n_eval_episodes=5):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        
        # Armazenar resultados das avaliações
        self.evaluations_timesteps = []
        self.evaluations_results = []
        self.evaluations_distances = []
        self.evaluations_lengths = []
        
    def _on_step(self) -> bool:
        # Avaliar periodicamente
        if self.num_timesteps % self.eval_freq == 0:
            print(f"Avaliando no timestep {self.num_timesteps}...")
            
            # Avaliar o modelo atual
            episode_rewards = []
            episode_distances = []
            episode_lengths = []
            
            for _ in range(self.n_eval_episodes):
                obs = self.eval_env.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]  # Handle new gym API
                
                done = False
                episode_reward = 0
                episode_length = 0
                initial_x = None
                max_x = -float('inf')
                
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = self.eval_env.step(action)
                    
                    # Capturar posição x
                    try:
                        current_x = self.eval_env.data.qpos[0]
                        if initial_x is None:
                            initial_x = current_x
                        max_x = max(max_x, current_x)
                    except:
                        if initial_x is None:
                            initial_x = 0
                        max_x = max(max_x, 0)
                    
                    episode_reward += reward
                    episode_length += 1
                    done = terminated or truncated
                
                episode_rewards.append(episode_reward)
                episode_distances.append(max_x - initial_x if initial_x is not None else 0)
                episode_lengths.append(episode_length)
            
            # Armazenar resultados
            self.evaluations_timesteps.append(self.num_timesteps)
            self.evaluations_results.append(np.mean(episode_rewards))
            self.evaluations_distances.append(np.mean(episode_distances))
            self.evaluations_lengths.append(np.mean(episode_lengths))
            
            print(f"  Recompensa média: {np.mean(episode_rewards):.1f}")
            print(f"  Distância média: {np.mean(episode_distances):.2f}m")
            
        return True

def make_env():
    """Criar ambiente básico"""
    env = gym.make(ENV_ID)
    return env

# Criar ambientes
print("🏃 Criando ambientes...")
train_env_ppo = DummyVecEnv([make_env])
train_env_sac = DummyVecEnv([make_env])
eval_env_ppo = make_env()
eval_env_sac = make_env()

# Inicializar modelos
print("🤖 Inicializando modelos...")
model_ppo = PPO("MlpPolicy", train_env_ppo, verbose=1)
model_sac = SAC("MlpPolicy", train_env_sac, verbose=1)

# Criar callbacks
ppo_callback = LearningCurveLogger(eval_env_ppo, eval_freq=5000, n_eval_episodes=3)
sac_callback = LearningCurveLogger(eval_env_sac, eval_freq=5000, n_eval_episodes=3)

# Treinar PPO
print("="*50)
print("🏃 Treinando PPO...")
print(f"Timesteps: {TIMESTEPS:,}")
print("="*50)
start_time = time.time()
model_ppo.learn(total_timesteps=TIMESTEPS, callback=ppo_callback)
ppo_time = time.time() - start_time
model_ppo.save("humanoid_ppo")
print(f"✅ PPO concluído em {ppo_time/60:.1f} minutos")

# Treinar SAC
print("="*50)
print("🏃 Treinando SAC...")
print(f"Timesteps: {TIMESTEPS:,}")
print("="*50)
start_time = time.time()
model_sac.learn(total_timesteps=TIMESTEPS, callback=sac_callback)
sac_time = time.time() - start_time
model_sac.save("humanoid_sac")
print(f"✅ SAC concluído em {sac_time/60:.1f} minutos")

# Verificar se temos dados
print(f"\n📊 Dados coletados:")
print(f"PPO - Avaliações: {len(ppo_callback.evaluations_results)}")
print(f"SAC - Avaliações: {len(sac_callback.evaluations_results)}")

# Se não temos dados das curvas, fazer avaliação final
if len(ppo_callback.evaluations_results) == 0 or len(sac_callback.evaluations_results) == 0:
    print("⚠️  Poucos dados de curvas, fazendo avaliação final...")
    
    # Avaliação final robusta
    print("🎯 Avaliação final PPO...")
    ppo_final_rewards = []
    ppo_final_distances = []
    ppo_final_lengths = []
    
    for ep in range(10):
        obs = eval_env_ppo.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
            
        done = False
        episode_reward = 0
        episode_length = 0
        initial_x = None
        max_x = -float('inf')
        
        while not done:
            action, _ = model_ppo.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_ppo.step(action)
            
            try:
                current_x = eval_env_ppo.data.qpos[0]
                if initial_x is None:
                    initial_x = current_x
                max_x = max(max_x, current_x)
            except:
                if initial_x is None:
                    initial_x = 0
                max_x = max(max_x, 0)
            
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        ppo_final_rewards.append(episode_reward)
        ppo_final_distances.append(max_x - initial_x if initial_x is not None else 0)
        ppo_final_lengths.append(episode_length)
    
    print("🎯 Avaliação final SAC...")
    sac_final_rewards = []
    sac_final_distances = []
    sac_final_lengths = []
    
    for ep in range(10):
        obs = eval_env_sac.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
            
        done = False
        episode_reward = 0
        episode_length = 0
        initial_x = None
        max_x = -float('inf')
        
        while not done:
            action, _ = model_sac.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env_sac.step(action)
            
            try:
                current_x = eval_env_sac.data.qpos[0]
                if initial_x is None:
                    initial_x = current_x
                max_x = max(max_x, current_x)
            except:
                if initial_x is None:
                    initial_x = 0
                max_x = max(max_x, 0)
            
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        sac_final_rewards.append(episode_reward)
        sac_final_distances.append(max_x - initial_x if initial_x is not None else 0)
        sac_final_lengths.append(episode_length)
    
    # Adicionar dados finais se não temos curvas
    if len(ppo_callback.evaluations_results) == 0:
        ppo_callback.evaluations_timesteps = [TIMESTEPS]
        ppo_callback.evaluations_results = [np.mean(ppo_final_rewards)]
        ppo_callback.evaluations_distances = [np.mean(ppo_final_distances)]
        ppo_callback.evaluations_lengths = [np.mean(ppo_final_lengths)]
    
    if len(sac_callback.evaluations_results) == 0:
        sac_callback.evaluations_timesteps = [TIMESTEPS]
        sac_callback.evaluations_results = [np.mean(sac_final_rewards)]
        sac_callback.evaluations_distances = [np.mean(sac_final_distances)]
        sac_callback.evaluations_lengths = [np.mean(sac_final_lengths)]

# Estatísticas finais
print(f"\n📈 RESULTADOS FINAIS:")
ppo_final_reward = ppo_callback.evaluations_results[-1] if ppo_callback.evaluations_results else 0
sac_final_reward = sac_callback.evaluations_results[-1] if sac_callback.evaluations_results else 0
ppo_final_distance = ppo_callback.evaluations_distances[-1] if ppo_callback.evaluations_distances else 0
sac_final_distance = sac_callback.evaluations_distances[-1] if sac_callback.evaluations_distances else 0

print(f"PPO - Recompensa final: {ppo_final_reward:.1f}")
print(f"PPO - Distância final: {ppo_final_distance:.2f}m")
print(f"SAC - Recompensa final: {sac_final_reward:.1f}")
print(f"SAC - Distância final: {sac_final_distance:.2f}m")

# Determinar vencedor
winner = "PPO" if ppo_final_reward > sac_final_reward else "SAC"
winner_reward = max(ppo_final_reward, sac_final_reward)
distance_winner = "PPO" if ppo_final_distance > sac_final_distance else "SAC"

print(f"\n🏆 VENCEDOR (Recompensa): {winner} ({winner_reward:.1f})")
print(f"🏃 VENCEDOR (Distância): {distance_winner}")

# Criar visualizações
plt.figure(figsize=(15, 10))

# 1. Curvas de aprendizado - Recompensa
plt.subplot(2, 3, 1)
if len(ppo_callback.evaluations_timesteps) > 1:
    plt.plot(ppo_callback.evaluations_timesteps, ppo_callback.evaluations_results, 
             'o-', label="PPO", linewidth=2, color='blue', markersize=6)
else:
    plt.bar([1], [ppo_final_reward], width=0.4, label="PPO", color='blue', alpha=0.7)

if len(sac_callback.evaluations_timesteps) > 1:
    plt.plot(sac_callback.evaluations_timesteps, sac_callback.evaluations_results, 
             'o-', label="SAC", linewidth=2, color='orange', markersize=6)
else:
    plt.bar([1.5], [sac_final_reward], width=0.4, label="SAC", color='orange', alpha=0.7)

plt.xlabel("Timesteps" if len(ppo_callback.evaluations_timesteps) > 1 else "Algoritmo")
plt.ylabel("Recompensa Média")
plt.title("Performance - Recompensa")
plt.legend()
plt.grid(alpha=0.3)

# 2. Curvas de aprendizado - Distância
plt.subplot(2, 3, 2)
if len(ppo_callback.evaluations_timesteps) > 1:
    plt.plot(ppo_callback.evaluations_timesteps, ppo_callback.evaluations_distances, 
             'o-', label="PPO", linewidth=2, color='blue', markersize=6)
else:
    plt.bar([1], [ppo_final_distance], width=0.4, label="PPO", color='blue', alpha=0.7)

if len(sac_callback.evaluations_timesteps) > 1:
    plt.plot(sac_callback.evaluations_timesteps, sac_callback.evaluations_distances, 
             'o-', label="SAC", linewidth=2, color='orange', markersize=6)
else:
    plt.bar([1.5], [sac_final_distance], width=0.4, label="SAC", color='orange', alpha=0.7)

plt.xlabel("Timesteps" if len(ppo_callback.evaluations_timesteps) > 1 else "Algoritmo")
plt.ylabel("Distância Média (m)")
plt.title("Performance - Distância")
plt.legend()
plt.grid(alpha=0.3)

# 3. Durações
plt.subplot(2, 3, 3)
if len(ppo_callback.evaluations_timesteps) > 1:
    plt.plot(ppo_callback.evaluations_timesteps, ppo_callback.evaluations_lengths, 
             'o-', label="PPO", linewidth=2, color='blue', markersize=6)
else:
    plt.bar([1], [ppo_callback.evaluations_lengths[-1] if ppo_callback.evaluations_lengths else 0], 
            width=0.4, label="PPO", color='blue', alpha=0.7)

if len(sac_callback.evaluations_timesteps) > 1:
    plt.plot(sac_callback.evaluations_timesteps, sac_callback.evaluations_lengths, 
             'o-', label="SAC", linewidth=2, color='orange', markersize=6)
else:
    plt.bar([1.5], [sac_callback.evaluations_lengths[-1] if sac_callback.evaluations_lengths else 0], 
            width=0.4, label="SAC", color='orange', alpha=0.7)

plt.xlabel("Timesteps" if len(ppo_callback.evaluations_timesteps) > 1 else "Algoritmo")
plt.ylabel("Passos por Episódio")
plt.title("Duração dos Episódios")
plt.legend()
plt.grid(alpha=0.3)

# 4. Comparação final
plt.subplot(2, 3, 4)
algorithms = ['PPO', 'SAC']
rewards = [ppo_final_reward, sac_final_reward]
colors = ['blue', 'orange']

bars = plt.bar(algorithms, rewards, color=colors, alpha=0.7)
plt.ylabel("Recompensa Final")
plt.title("Comparação Final - Recompensa")
plt.grid(axis='y', alpha=0.3)

# Adicionar valores nas barras
for bar, reward in zip(bars, rewards):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rewards)*0.01,
             f'{reward:.1f}', ha='center', va='bottom', fontweight='bold')

# 5. Distância final
plt.subplot(2, 3, 5)
distances = [ppo_final_distance, sac_final_distance]
bars = plt.bar(algorithms, distances, color=colors, alpha=0.7)
plt.ylabel("Distância Final (m)")
plt.title("Comparação Final - Distância")
plt.grid(axis='y', alpha=0.3)

for bar, dist in zip(bars, distances):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(distances)*0.01,
             f'{dist:.2f}m', ha='center', va='bottom', fontweight='bold')

# 6. Resumo
plt.subplot(2, 3, 6)
plt.axis('off')

summary_text = f"""
📊 RESUMO DO EXPERIMENTO

⚙️ Configuração:
  • Timesteps: {TIMESTEPS:,}
  • Ambiente: {ENV_ID}
  • Avaliações: {len(ppo_callback.evaluations_results)} pontos

🏆 Performance Final:
  • PPO: {ppo_final_reward:.1f} pontos
  • SAC: {sac_final_reward:.1f} pontos
  • Vencedor: {winner}

🏃 Distância Percorrida:
  • PPO: {ppo_final_distance:.2f}m
  • SAC: {sac_final_distance:.2f}m  
  • Melhor: {distance_winner}

⏱️ Tempo de Treinamento:
  • PPO: {ppo_time/60:.1f} min
  • SAC: {sac_time/60:.1f} min

✅ Modelos salvos:
  • humanoid_ppo.zip
  • humanoid_sac.zip
"""

plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))

plt.tight_layout()
plt.savefig('humanoid_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Análise salva em: humanoid_comparison.png")
print(f"📁 Modelos salvos: humanoid_ppo.zip, humanoid_sac.zip")

# Cleanup
train_env_ppo.close()
train_env_sac.close()
eval_env_ppo.close()
eval_env_sac.close()
