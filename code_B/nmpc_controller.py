import numpy as np
import torch
from scipy.optimize import minimize
from cartpole_dynamics import CartPolePhysics
from train_residual import ResidualMLP


class NeuralNMPCController:
    def __init__(self, physics_env, N=10, dt=0.02):
        """
        N: 预测时域 (Prediction Horizon) - 预测未来10步 (0.2秒) 的演化
        dt: 采样时间
        """
        self.env = physics_env
        self.N = N
        self.dt = dt

        # 1. 状态加权矩阵与控制加权因子 (根据经典控制理论经验微调)
        self.Q_x = 12.0  # 小车位移跟踪权重 (让小车死死咬住目标轨迹)
        self.Q_x_dot = 1.0  # 小车线速度抑制权重
        self.Q_theta = 25.0  # 摆杆角度直立权重 (大幅增加权重，防止摆杆倒下)
        self.Q_theta_dot = 1.5  # 摆杆角速度抑制权重
        self.R = 0.01  # 控制输入约束权重 (惩罚过大的水平推力变化)

        # 2. 物理执行器的硬件输出饱和截断限制 (推力最大值限制在 [-15N, 15N])
        self.u_min = -15.0
        self.u_max = 15.0
        self.bounds = [(self.u_min, self.u_max) for _ in range(self.N)]

        # 3. 载入固化好的 PyTorch 残差神经网络模型
        self.nn_model = ResidualMLP()
        try:
            self.nn_model.load_state_dict(torch.load("./residual_mlp.pth"))
            self.nn_model.eval()  # 切换为测试评估模式，关闭梯度计算提升执行效率
            print("Successfully loaded pre-trained Residual MLP for NMPC.")
        except FileNotFoundError:
            print("Warning: residual_mlp.pth not found. Please ensure train_residual.py ran correctly.")

    def _predict_next_state(self, current_state, u, enable_nn):
        """
        核心滚动时域状态预测链
        """
        # A. 机理动力学演化 (控制器已知的名义公式)
        nominal_next = self.env.rk4_step(current_state, u, self.dt, mode='nominal')

        if enable_nn:
            # B. 神经网络在线残差修正
            # 拼接 4维状态 + 1维控制输入 = 5维网络输入
            input_feat = np.append(current_state, u)
            input_tensor = torch.tensor(input_feat, dtype=torch.float32).unsqueeze(0)

            with torch.no_grad():
                predicted_residual = self.nn_model(input_tensor).numpy()[0]

            # 联合补偿：名义预测值 + 神经网络预测的摩擦残差破坏 = 逼近真实的未来状态
            return nominal_next + predicted_residual
        else:
            # 传统 NMPC：由于丧失了对摩擦阻尼的感知，它执迷不悟地只相信名义方程
            return nominal_next

    def _objective_function(self, u_sequence, current_state, x_ref_seq, enable_nn):
        """
        优化命题的目标函数 (Cost Function)：计算未来预测周期内的累计跟踪误差
        u_sequence: 长度为 N 的一维数组，代表求解器正在试探的未来控制序列
        """
        cost = 0.0
        state = current_state.copy()

        for k in range(self.N):
            # 滚动前向推演一步
            state = self._predict_next_state(state, u_sequence[k], enable_nn)

            # 累加状态误差惩罚
            x_error = state[0] - x_ref_seq[k]
            cost += self.Q_x * (x_error ** 2)
            cost += self.Q_x_dot * (state[1] ** 2)
            cost += self.Q_theta * (state[2] ** 2)  # 期望摆杆theta始终保持接近0 (直立)
            cost += self.Q_theta_dot * (state[3] ** 2)

            # 累加控制能量耗损惩罚
            cost += self.R * (u_sequence[k] ** 2)

        return cost

    def compute_control_input(self, current_state, current_step, total_sim_steps, enable_nn=True):
        """
        在每个采样时刻在线求解 NLP 命题。
        """
        # 生成未来时域 N 步内，小车位移需要跟踪的参考轨迹 (设定目标：幅值为0.5m的正弦波)
        future_times = (current_step + np.arange(self.N)) * self.dt
        x_ref_seq = 0.5 * np.sin(2.0 * np.pi * 0.4 * future_times)  # 0.4Hz 摆动跟踪

        # 求解器初值猜测：全部用 0 进行暖启动
        u_init = np.zeros(self.N)

        # 调用 scipy SLSQP 求解器在线滚动优化
        res = minimize(
            fun=self._objective_function,
            x0=u_init,
            args=(current_state, x_ref_seq, enable_nn),
            method='SLSQP',
            bounds=self.bounds,
            options={'ftol': 1e-3, 'maxiter': 15}  # 严格限制迭代步数，极力榨取Python极其脆弱的实时性
        )

        # 根据模型预测控制（MPC）的滚动时域原理：
        # 即使算出了未来 N 步的动作序列 res.x，也只将第一步的动作交付执行器
        optimal_u = res.x[0]
        return optimal_u


if __name__ == "__main__":
    # 局部单元健全性测试
    env = CartPolePhysics()
    controller = NeuralNMPCController(env, N=10, dt=0.02)

    state_sample = np.array([0.0, 0.0, 0.05, 0.0])  # 摆杆歪了0.05弧度
    u_computed = controller.compute_control_input(state_sample, current_step=0, total_sim_steps=100, enable_nn=True)
    print("\n--- NMPC 求解器计算完毕 ---")
    print("SLSQP 求解出的当前最优控制推力输出 u:", u_computed, "牛顿")