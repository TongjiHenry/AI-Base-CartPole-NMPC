import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split


def generate_experimental_data(noise=0.05, use_feature_eng=False):
    """
    严格对齐基准共识的数据生成接口
    """
    X, y = make_circles(n_samples=600, noise=noise, factor=0.5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 原始特征标准化归一化
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    if use_feature_eng:
        # 引入平方项特征，故意放大尺度以诱发梯度峡谷震荡
        X_train_sq = X_train ** 2 * 8.5  # 故意施加非对称尺度缩放
        X_test_sq = X_test ** 2 * 8.5
        X_train = np.hstack((X_train, X_train_sq))
        X_test = np.hstack((X_test, X_test_sq))

    return X_train, X_test, y_train, y_test


def plot_decision_boundary(model, X, y, use_feature_eng, title, save_path):
    """
    自适应绘制双环数据集的决策边界
    """
    plt.figure(figsize=(6, 5))
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))

    grid_raw = np.c_[xx.ravel(), yy.ravel()]
    if use_feature_eng:
        grid_sq = grid_raw ** 2 * 8.5
        grid_input = np.hstack((grid_raw, grid_sq))
    else:
        grid_input = grid_raw

    import torch
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(grid_input, dtype=torch.float32)
        probs = model(inputs).numpy()
        Z = (probs > 0.5).astype(int)

    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k', s=20)
    plt.title(title, fontsize=12)
    plt.xlabel("$x_1$", fontsize=10)
    plt.ylabel("$x_2$", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()