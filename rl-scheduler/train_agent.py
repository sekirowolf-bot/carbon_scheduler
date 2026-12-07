import os
import logging
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy
from environment import CarbonSchedulerEnv

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def train(total_timesteps: int = 100000, save_path: str = 'policies/ppo_carbon_scheduler'):
    logger.info("Initializing environment...")
    env = CarbonSchedulerEnv()
    
    # Check environment validity
    check_env(env, warn=True)
    
    logger.info("Creating PPO Agent...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./tensorboard/"
    )
    
    logger.info(f"Training agent for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    
    logger.info(f"Saving model to {save_path}.zip...")
    model.save(save_path)
    
    return model, env

def evaluate(model_path: str, episodes: int = 100):
    logger.info(f"Evaluating model {model_path} over {episodes} episodes...")
    env = CarbonSchedulerEnv()
    model = PPO.load(model_path, env=env)
    
    # Evaluate PPO
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=episodes, return_episode_rewards=True)
    
    # Manual evaluation to collect metrics
    ppo_carbon = []
    ppo_violations = 0
    
    random_carbon = []
    random_violations = 0
    
    greedy_carbon = []
    greedy_violations = 0
    
    # Run PPO
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            ppo_carbon.append(info['carbon_emitted'])
            if info.get('deadline_violated', False):
                ppo_violations += 1
                
    # Run Random Baseline
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, done, _, info = env.step(action)
            random_carbon.append(info['carbon_emitted'])
            if info.get('deadline_violated', False):
                random_violations += 1
                
    # Run Greedy Baseline (always pick lowest carbon now)
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            # Observation indices: 0: IN-SO, 4: DK-DK1, 8: IS, 12: DE (carbon is first in 4-tuple)
            carbons = [obs[0], obs[4], obs[8], obs[12]]
            best_node = np.argmin(carbons)
            action = best_node * 3 # Action corresponding to best node, defer = 0
            
            obs, reward, done, _, info = env.step(action)
            greedy_carbon.append(info['carbon_emitted'])
            if info.get('deadline_violated', False):
                greedy_violations += 1
                
    logger.info("\n--- Evaluation Results ---")
    logger.info(f"PPO Agent - Mean Reward: {np.mean(mean_reward):.2f} +/- {np.std(mean_reward):.2f}")
    
    logger.info("\nCarbon Emissions (Average per step):")
    logger.info(f"  PPO Agent:   {np.mean(ppo_carbon):.2f} gCO2")
    logger.info(f"  Greedy:      {np.mean(greedy_carbon):.2f} gCO2")
    logger.info(f"  Random:      {np.mean(random_carbon):.2f} gCO2")
    
    logger.info("\nDeadline Violations (Total):")
    logger.info(f"  PPO Agent:   {ppo_violations}")
    logger.info(f"  Greedy:      {greedy_violations}")
    logger.info(f"  Random:      {random_violations}")
    
if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(script_dir, 'policies/ppo_carbon_scheduler')
    
    train(total_timesteps=100000, save_path=save_path)
    evaluate(model_path=save_path, episodes=100)
