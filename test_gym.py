import gymnasium as gym
import time

print("正在启动 CartPole 验证环境...")

# 1. 创建经典的平衡杆环境，指定渲染模式为人类视觉模式
env = gym.make("CartPole-v1", render_mode="human")

# 2. 重置环境，获取初始状态
state, info = env.reset()
print(f"✅ Gymnasium 启动成功！初始状态: {state}")

# 3. 让小车随机决策运行 100 步
for step in range(100):
    # 随机选择一个动作（0: 向左推, 1: 向右推）
    action = env.action_space.sample()
    
    # 执行动作，环境返回下一步的数据
    next_state, reward, terminated, truncated, info = env.step(action)
    
    # 如果游戏结束（杆子倒了），重置环境
    if terminated or truncated:
        state, info = env.reset()
        print("--- 杆子倒啦！重置环境 ---")
        
    time.sleep(0.02) # 控制一下刷新速度

# 4. 关闭环境
env.close()
print("验证脚本运行完毕！")