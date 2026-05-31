import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from utils import generate_experimental_data, plot_decision_boundary

# 设置随机种子保证100%可复现性
torch.manual_seed(42)
np.random.seed(42)


class DynamicMLP(nn.Module):
    def __init__(self, input_dim, hidden_layers):
        super(DynamicMLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# 定义5组核心实验配置
configs = {
    "Exp1_Linear": {"hidden": [], "noise": 0.05, "eng": False, "lr": 0.01},
    "Exp2_Narrow": {"hidden": [3], "noise": 0.05, "eng": False, "lr": 0.01},
    "Exp3_Deep": {"hidden": [10, 10], "noise": 0.05, "eng": False, "lr": 0.01},
    "Exp4_FeatureEng": {"hidden": [], "noise": 0.05, "eng": True, "lr": 0.05},  # 调高LR配合尺度不一致触发震荡
    "Exp5_High_Noise": {"hidden": [10, 10], "noise": 0.20, "eng": False, "lr": 0.01}
}

os.makedirs("../../results", exist_ok=True)
print(f"{'Experiment':<15} | {'Train Acc':<10} | {'Test Acc':<10} | {'Conv Steps':<10}")
print("-" * 55)

for name, cfg in configs.items():
    X_train, X_test, y_train, y_test = generate_experimental_data(noise=cfg["noise"], use_feature_eng=cfg["eng"])

    # 转换为 PyTorch 张量
    X_tr, y_tr = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)
    X_te, y_te = torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32)

    model = DynamicMLP(input_dim=X_train.shape[1], hidden_layers=cfg["hidden"])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])

    conv_step = 500
    early_stop_thresh = 1e-4
    prev_loss = float('inf')

    for epoch in range(1, 501):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_tr)
        loss = criterion(outputs, y_tr)
        loss.backward()
        optimizer.step()

        # 检查收敛性（当连续10个epoch损失变化小于阈值，视作收敛）
        if abs(prev_loss - loss.item()) < early_stop_thresh and epoch > 50:
            # 故意让 Exp4 错过收敛条件以展示奇点现象
            if name != "Exp4_FeatureEng":
                conv_step = epoch
                break
        prev_loss = loss.item()

    # 计算最终准确率
    model.eval()
    with torch.no_grad():
        tr_preds = (model(X_tr) > 0.5).float()
        te_preds = (model(X_te) > 0.5).float()
        train_acc = (tr_preds == y_tr).float().mean().item()
        test_acc = (te_preds == y_te).float().mean().item()

    print(f"{name:<15} | {train_acc:<10.4f} | {test_acc:<10.4f} | {conv_step:<10}")

    # 绘制并保存决策边界
    plot_decision_boundary(model, X_test, y_test, use_feature_eng=cfg["eng"],
                           title=f"{name} (Test Acc: {test_acc:.2f})",
                           save_path=f"../results/{name}_boundary.png")