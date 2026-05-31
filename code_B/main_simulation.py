import os
import time
import numpy as np
import matplotlib.pyplot as plt
from cartpole_dynamics import CartPolePhysics
from nmpc_controller import NeuralNMPCController


def run_closed_loop_simulation(enable_nn):
    """
    闭环控制仿真主循环
    """
    env = CartPolePhysics()
    controller = NeuralNMPCController(env, N=10, dt=0.02)

    # 统一闭环仿真参数
    dt = 0.02
    sim_time = 4.0  # 仿真持续4秒
    steps = int(sim_time / dt)

    # 初始化状态: 小车静止于原点，摆杆偏离垂直点 0.05 rad (约 2.86°)
    state = np.array([0.0, 0.0, 0.05, 0.0])

    # 初始化历史数据记录器
    history_time = []
    history_x = []
    history_x_ref = []
    history_theta = []
    history_u = []
    history_solve_time = []

    print(f"\n开始启动 {'Neural NMPC (残差补偿)' if enable_nn else 'Traditional NMPC (未补偿)'} 闭环控制仿真...")

    for step in range(steps):
        t = step * dt

        # 计算当前的跟踪目标轨迹 (幅值 0.5m, 频率 0.4Hz 的正弦波)
        x_ref = 0.5 * np.sin(2.0 * np.pi * 0.4 * t)

        # 记录求解耗时以定量评估实时性瓶颈
        start_time = time.time()
        u = controller.compute_control_input(state, current_step=step, total_sim_steps=steps, enable_nn=enable_nn)
        solve_time = time.time() - start_time

        # 记录数据
        history_time.append(t)
        history_x.append(state[0])
        history_x_ref.append(x_ref)
        history_theta.append(state[2])
        history_u.append(u)
        history_solve_time.append(solve_time)

        # 将算出的控制动作交付“真实世界环境”执行，演化出下一时刻的真实状态
        state = env.rk4_step(state, u, dt, mode='true')

        if (step + 1) % 40 == 0:
            print(f"进度: {step + 1}/{steps} 步 | 当前单步求解耗时: {solve_time * 1000:.1f} ms")

    return {
        "time": np.array(history_time),
        "x": np.array(history_x),
        "x_ref": np.array(history_x_ref),
        "theta": np.array(history_theta),
        "u": np.array(history_u),
        "solve_time": np.array(history_solve_time)
    }


if __name__ == "__main__":
    # 1. 分别跑两组闭环控制系统
    res_traditional = run_closed_loop_simulation(enable_nn=False)
    res_neural = run_closed_loop_simulation(enable_nn=True)

    # 2. 定量统计学术核心指标：RMSE 跟踪误差
    rmse_x_trad = np.sqrt(np.mean((res_traditional["x"] - res_traditional["x_ref"]) ** 2))
    rmse_x_neu = np.sqrt(np.mean((res_neural["x"] - res_neural["x_ref"]) ** 2))

    rmse_theta_trad = np.sqrt(np.mean(res_traditional["theta"] ** 2))
    rmse_theta_neu = np.sqrt(np.mean(res_neural["theta"] ** 2))

    # 3. 统计实时性瓶颈指标
    avg_time_trad = np.mean(res_traditional["solve_time"])
    avg_time_neu = np.mean(res_neural["solve_time"])

    print("\n" + "=" * 20 + " 闭环控制定量评估报告 " + "=" * 20)
    print(
        f"传统 NMPC  -> 小车位移 RMSE: {rmse_x_trad:.4f} m | 摆杆角度 RMSE: {rmse_theta_trad:.4f} rad | 单步平均耗时: {avg_time_trad * 1000:.1f} ms (约 {1.0 / avg_time_trad:.2f} Hz)")
    print(
        f"Neural NMPC -> 小车位移 RMSE: {rmse_x_neu:.4f} m | 摆杆角度 RMSE: {rmse_theta_neu:.4f} rad | 单步平均耗时: {avg_time_neu * 1000:.1f} ms (约 {1.0 / avg_time_neu:.2f} Hz)")
    print("=" * 61)

    # 4. 调用 matplotlib 绘制双栏学术对比曲线图
    os.makedirs("../results", exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)

    # 子图1：小车位移跟踪对比曲线
    axes[0].plot(res_traditional["time"], res_traditional["x_ref"], 'k--', label="Reference Target")
    axes[0].plot(res_traditional["time"], res_traditional["x"], 'r-', label="Traditional NMPC")
    axes[0].plot(res_neural["time"], res_neural["x"], 'b-', label="Neural NMPC (Ours)")
    axes[0].set_ylabel("Cart Position (m)", fontsize=11)
    axes[0].grid(True, linestyle=':')
    axes[0].legend(loc="upper right")
    axes[0].set_title("Closed-loop Trajectory Tracking Performance Comparison", fontsize=12)

    # 子图2：摆杆倾角稳定对比曲线
    axes[1].plot(res_traditional["time"], res_traditional["theta"], 'r-', label="Traditional NMPC")
    axes[1].plot(res_neural["time"], res_neural["theta"], 'b-', label="Neural NMPC (Ours)")
    axes[1].set_ylabel("Pole Angle (rad)", fontsize=11)
    axes[1].grid(True, linestyle=':')
    axes[1].legend(loc="upper right")

    # 子图3：控制动作推力输入输出曲线
    axes[2].plot(res_traditional["time"], res_traditional["u"], 'r-', label="Traditional NMPC")
    axes[2].plot(res_neural["time"], res_neural["u"], 'b-', label="Neural NMPC (Ours)")
    axes[2].set_xlabel("Time (seconds)", fontsize=11)
    axes[2].set_ylabel("Control Force U (N)", fontsize=11)
    axes[2].grid(True, linestyle=':')
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    # 保存至通用结果目录
    plot_path = "../results/ModuleB_Tracking_Comparison.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"\n高清学术闭环性能跟踪图已自动输出至: {plot_path}")