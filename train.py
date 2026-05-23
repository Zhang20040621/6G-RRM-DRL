import os
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
# 引入我们刚刚在 telecom_env.py 里写好的基站环境类
from telecom_env import BaseStationEnv

def main():
    # 1. 实例化自定义的通信基站环境
    env = BaseStationEnv()
    
    print("🤖 正在初始化 PPO 强化学习智能体...")
    # 2. 引入 PPO 算法，使用多层感知机策略（MlpPolicy）
    # verbose=1 表示打印训练日志
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, tensorboard_log="./tensorboard_logs/")
    
    # 3. 让 AI 开始训练（设置总步数为 20000 步）
    print("🚀 开始训练 AI 调度策略，请稍候...")
    model.learn(total_timesteps=300000)
    print("🏁 训练完成！")
    
    # 4. 保存训练好的模型
    model_name = "ppo_basestation_model"
    model.save(model_name)
    print(f"💾 模型已成功保存为 {model_name}.zip")
    
    # 5. 测试训练出来的 AI 到底有多聪明
    print("\n📊 开始评估训练后的 AI 性能...")
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    print(f" 平均每回合系统总吞吐量收益 (Reward): {mean_reward:.2f} +/- {std_reward:.2f}")

if __name__ == "__main__":
    main()