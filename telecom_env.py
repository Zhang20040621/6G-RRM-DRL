import gymnasium as gym
from gymnasium import spaces
import numpy as np

class BaseStationEnv(gym.Env):
    """
    4.0 旗舰版环境：5用户高动态移动场景
    集成：大尺度路损 + 对数正态阴影衰落 + 瑞利快衰落 + 用户动态位移轨迹
    """
    def __init__(self):
        super(BaseStationEnv, self).__init__()
        
        # 1. 扩展为 5 个用户，动作空间变为 10 维连续 Box
        # action[0:5]: 5个用户的功率权重比例; action[5:10]: 5个用户的带宽权重比例
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)
        
        # 2. 状态空间变为 10 维：5个用户的实时复合信道增益 + 5个用户的缓存队列积压长度
        low_bound = np.zeros(10, dtype=np.float32)
        high_bound = np.concatenate([np.ones(5)*20.0, np.ones(5)*150.0]).astype(np.float32)
        self.observation_space = spaces.Box(low=low_bound, high=high_bound, dtype=np.float32)
        
        # 核心通信物理参数（量纲对齐优化）
        self.total_power = 60.0
        self.total_bandwidth = 25.0
        self.noise_power = 0.005
        self.max_queue_size = 120    # 放宽队列上限
        self.max_steps = 150
        
        # 5个用户的初始距离（米）
        self.user_distances = np.array([25.0, 45.0, 70.0, 95.0, 130.0], dtype=np.float32)
        
        self.channels = np.zeros(5, dtype=np.float32)
        self.queues = np.zeros(5, dtype=np.float32)
        self.steps_counter = 0

    def _update_user_positions_and_channels(self):
        """
        核心物理引擎：模拟用户高动态随机游走，并计算标准三层复合信道增益
        """
        # 1. 模拟用户移动：每一步用户随机朝向或背离基站移动 -2.0m 到 +2.0m
        mobility = np.random.uniform(-2.0, 2.0, size=(5,)).astype(np.float32)
        self.user_distances = np.clip(self.user_distances + mobility, 10.0, 200.0) # 限制在 10m-200m 范围内
        
        # 2. 第一层：大尺度路径损耗 (路损指数设为标准城市环境 2.8)
        path_loss = 100.0 / (self.user_distances ** 2.8)
        
        # 3. 第二层：中尺度对数正态阴影衰落 (Shadowing, 标准差设为 4dB)
        shadowing_db = np.random.normal(0, 4.0, size=(5,))
        shadowing_linear = 10 ** (shadowing_db / 10.0)
        
        # 4. 第三层：小尺度瑞利快衰落 (Rayleigh Fading)
        fast_fading = np.random.exponential(1.0, size=(5,)).astype(np.float32)
        
        # 5. 三者叠加，生成最终复合信道增益
        self.channels = path_loss * shadowing_linear * fast_fading

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps_counter = 0
        
        # 重置用户距离与信道
        self.user_distances = np.array([25.0, 45.0, 70.0, 95.0, 130.0], dtype=np.float32)
        self._update_user_positions_and_channels()
        self.queues = np.random.randint(5, 20, size=(5,)).astype(np.float32)
        
        state = np.concatenate([self.channels, self.queues])
        return state, {}

    def step(self, action):
        self.steps_counter += 1
        
        # 动作空间切片与守恒归一化
        p_act = action[0:5]
        b_act = action[5:10]
        power_weights = p_act / (np.sum(p_act) + 1e-6)
        bandwidth_weights = b_act / (np.sum(b_act) + 1e-6)
        
        allocated_p = power_weights * self.total_power
        allocated_b = bandwidth_weights * self.total_bandwidth
        
        # 5个移动用户的动态突发流量到达 (每步 0~3 个包)
        arrival_packets = np.random.randint(0, 4, size=(5,)).astype(np.float32)
        self.queues += arrival_packets
        
        # 并发业务吞吐量计算
        actual_served = np.zeros(5, dtype=np.float32)
        for i in range(5):
            if allocated_b[i] > 1e-3:
                # 经典香农定理
                snr = (allocated_p[i] * self.channels[i]) / (self.noise_power * allocated_b[i] + 1e-6)
                transmit_capability = allocated_b[i] * np.log2(1 + snr) * 6.0
                actual_served[i] = min(self.queues[i], int(transmit_capability))
                self.queues[i] -= actual_served[i]
        
        # 复合多目标奖励
        total_throughput = np.sum(actual_served)
        delay_penalty = -0.4 * np.sum(self.queues)
        fairness_penalty = -1.5 * np.std(self.queues)
        
        reward = float(total_throughput * 6.0 + delay_penalty + fairness_penalty)
        
        # 熔断机制
        terminated = False
        if np.any(self.queues >= self.max_queue_size):
            terminated = True
            reward -= 800.0
            
        truncated = self.steps_counter >= self.max_steps
        
        # 驱动物理引擎，演进下一时刻的位置和时变信道
        self._update_user_positions_and_channels()
        
        state = np.concatenate([self.channels, self.queues])
        info = {"throughput": total_throughput, "distances": self.user_distances.copy()}
        
        return state, reward, terminated, truncated, info