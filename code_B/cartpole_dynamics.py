import numpy as np


class CartPolePhysics:
    def __init__(self):
        # 统一的物理基本参数
        self.M = 1.0  # 滑块小车质量 (kg)
        self.m = 0.1  # 摆杆质量 (kg)
        self.L = 0.5  # 摆杆转动中心到质心的半长 (m)
        self.g = 9.81  # 重力加速度 (m/s^2)

        # 故意引入的未建模非线性物理摩擦参数（控制器不可见，仅环境可见）
        self.mu_cart = 0.15  # 小车导轨的库伦摩擦系数
        self.mu_pole = 0.02  # 摆杆轴承的粘性阻尼系数

    def nominal_dynamics(self, state, u):
        """
        名义机理动力学：标准的欧拉-拉格朗日方程（完全纯净，无任何摩擦力阻 purchased）
        这是 NMPC 控制器内部进行时域滚动预测时使用的数学模型。

        State: [x, x_dot, theta, theta_dot]
        u: 水平推力 F (Newton)
        """
        x, x_dot, theta, theta_dot = state

        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        # 严格推导的滑块倒立摆非线性状态空间加速度方程
        # 摆杆角加速度分母项
        temp = (self.M + self.m)
        denom = self.L * (4.0 / 3.0 - self.m * cos_t ** 2 / temp)

        # 算解析角加速度 theta_ddot
        theta_ddot = (self.g * sin_t + cos_t * (-u - self.m * self.L * theta_dot ** 2 * sin_t) / temp) / denom
        # 算解析线加速度 x_ddot
        x_ddot = (u + self.m * self.L * (theta_dot ** 2 * sin_t - theta_ddot * cos_t)) / temp

        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])

    def true_dynamics(self, state, u):
        """
        真实世界动力学：加入了滑块非线性库伦摩擦、摆杆时变空气阻力。
        用于仿真运行环境（Plant），控制器预测模型与此存在确定性残差。
        """
        x, x_dot, theta, theta_dot = state

        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        # 计算未建模摩擦力的物理贡献
        f_cart_friction = self.mu_cart * np.sign(x_dot)
        f_pole_friction = self.mu_pole * theta_dot

        # 将摩擦力作为未知扰动强行耦合进标准的欧拉-拉格朗日方程
        temp = (self.M + self.m)
        u_effective = u - f_cart_friction

        denom = self.L * (4.0 / 3.0 - self.m * cos_t ** 2 / temp)

        # 真实环境中的角加速度（受摆杆轴承阻尼影响）
        theta_ddot = (self.g * sin_t - f_pole_friction / (self.m * self.L) +
                      cos_t * (-u_effective - self.m * self.L * theta_dot ** 2 * sin_t) / temp) / denom

        # 真实环境中的线加速度（受导轨摩擦严重拖累）
        x_ddot = (u_effective + self.m * self.L * (theta_dot ** 2 * sin_t - theta_ddot * cos_t)) / temp

        return np.array([x_dot, x_ddot, theta_dot, theta_ddot])

    def rk4_step(self, state, u, dt, mode='true'):
        """
        高精度四阶龙格-库塔（Runge-Kutta 4th Order）数值积分器。
        拒绝一阶欧拉前向离散造成的累计数值漂移，保证仿真极其严谨。
        """
        if mode == 'true':
            f = self.true_dynamics
        else:
            f = self.nominal_dynamics

        k1 = f(state, u)
        k2 = f(state + 0.5 * dt * k1, u)
        k3 = f(state + 0.5 * dt * k2, u)
        k4 = f(state + dt * k3, u)

        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # 规范化角度 theta 限制在 [-pi, pi] 之间，防止 NMPC 滚动解算超范围时失效
        next_state[2] = (next_state[2] + np.pi) % (2 * np.pi) - np.pi
        return next_state


# 本地验证脚本：确保动力学不塌陷，可直接右键运行
if __name__ == "__main__":
    env = CartPolePhysics()
    test_state = np.array([0.0, 0.1, 0.1, 0.0])  # 初始状态
    test_u = 1.2  # 给一个推力

    nominal_next = env.rk4_step(test_state, test_u, dt=0.02, mode='nominal')
    true_next = env.rk4_step(test_state, test_u, dt=0.02, mode='true')

    print("名义模型单步演化后状态:", nominal_next)
    print("真实世界单步演化后状态:", true_next)
    print("两者之间的确定性机理残差（神经网络需要学习的目标）:", true_next - nominal_next)