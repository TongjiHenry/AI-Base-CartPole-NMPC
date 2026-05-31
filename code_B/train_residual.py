import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from cartpole_dynamics import CartPolePhysics

# 设置随机种子，保证实验数据100%可复现
torch.manual_seed(42)
np.random.seed(42)


class ResidualMLP(nn.Module):
    """
    专门用于拟合未建模机理残差的神经网络 (Residual Network)
    输入: [x, x_dot, theta, theta_dot, u] -> 5维
    输出: [delta_x, delta_x_dot, delta_theta, delta_theta_dot] -> 4维
    """

    def __init__(self):
        super(ResidualMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, state_action):
        return self.network(state_action)


def collect_training_data(env, num_samples=5000, dt=0.02):
    """
    在倒立摆的安全物理流形内进行大规模随机采样，收集机理残差数据集
    """
    X_data = []
    Y_data = []

    print("开始在物理空间内安全采样，生成机理残差数据集...")
    for _ in range(num_samples):
        # 严格限制在滑块倒立摆的物理边界内采样，避免脱离实际
        x = np.random.uniform(-1.5, 1.5)  # 小车位移 (m)
        x_dot = np.random.uniform(-2.0, 2.0)  # 小车速度 (m/s)
        theta = np.random.uniform(-0.3, 0.3)  # 摆杆小角度靠近垂直点 (rad)
        theta_dot = np.random.uniform(-3.0, 3.0)  # 摆杆角速度 (rad/s)
        u = np.random.uniform(-12.0, 12.0)  # 水平推力输入 (N)

        state = np.array([x, x_dot, theta, theta_dot])

        # 采集名义模型和真实环境在同一控制输入下的单步演化结果
        nominal_next = env.rk4_step(state, u, dt, mode='nominal')
        true_next = env.rk4_step(state, u, dt, mode='true')

        # 计算确定性机理残差（训练标签）
        residual = true_next - nominal_next

        # 拼接状态与控制量作为网络输入
        input_feature = np.append(state, u)

        X_data.append(input_feature)
        Y_data.append(residual)

    return torch.tensor(np.array(X_data), dtype=torch.float32), torch.tensor(np.array(Y_data), dtype=torch.float32)


if __name__ == "__main__":
    physics_env = CartPolePhysics()
    dt_step = 0.02

    # 1. 采集数据
    X_train, Y_train = collect_training_data(physics_env, num_samples=6000, dt=dt_step)

    # 2. 实例化网络与优化器
    model = ResidualMLP()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.003)

    # 3. 开启硬核拟合训练
    epochs = 150
    batch_size = 64
    print(f"\n开始构建 PyTorch 残差网络训练流，总计 {epochs} 个 Epoch...")

    for epoch in range(1, epochs + 1):
        # 简易小批量打乱采样
        permutation = torch.randperm(X_train.size()[0])
        epoch_loss = 0.0

        for i in range(0, X_train.size()[0], batch_size):
            indices = permutation[i:i + batch_size]
            batch_x, batch_y = X_train[indices], Y_train[indices]

            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_x.size(0)

        total_epoch_loss = epoch_loss / X_train.size(0)

        if epoch % 15 == 0 or epoch == 1:
            print(f"Epoch [{epoch:<3}/{epochs}] -> Mean Squared Error: {total_epoch_loss:.8f}")

    # 4. 保存模型权重，供后续 NMPC 求解器无缝在线调用
    model_path = "./residual_mlp.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\n残差回归网络训练完毕！模型权重已成功固化至: {model_path}")

    # 5. 现场验证网络泛化实力
    model.eval()
    with torch.no_grad():
        test_input = torch.tensor([[0.0, 0.1, 0.1, 0.0, 1.2]], dtype=torch.float32)
        pred_res = model(test_input).numpy()[0]
        print("\n--- 神经网络在线泛化能力交叉验证 ---")
        print("神经网络预测的机理残差:\n", pred_res)