import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np


def plot_scene(trajs, rot, candts, orig):
    """
    绘制交通场景。

    参数:
        trajs (list of ndarray): 轨迹列表，每条轨迹为 ndarray(50, 2)。
        rot (ndarray): 旋转矩阵，维度为 (2, 2)。
        candts (ndarray): 车道中心点，维度为 (x, 2)。
        orig (ndarray): 车辆当前位置，维度为 (2,)。
    """
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))

    # 绘制前两条轨迹
    for i, traj in enumerate(trajs[:2]):
        # 原始轨迹
        # ax.plot(traj[:, 0], traj[:, 1], 'o-', linewidth=2, markersize=4, label=f"Trajectory {i + 1} (Original)")
        # 旋转后的轨迹
        traj_rotated = np.dot(traj - orig, rot.T)  # 应用旋转矩阵
        ax.plot(traj_rotated[:, 0], traj_rotated[:, 1], 's-', linewidth=2, markersize=4,
                label=f"Trajectory {i + 1} (Rotated)")

    # 绘制车道中心点
    ax.scatter(candts[:, 0], candts[:, 1], c="green", marker="*", s=50, label="Lane Centers (candts)")

    # 绘制车辆当前位置
    ax.scatter(0, 0, c="red", marker="X", s=100, label="Vehicle Position (orig)")

    # 添加图例和标签
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title("Traffic Scene Visualization")
    ax.legend()
    ax.grid(True)

    # 显示图形
    plt.show()


with open('dataframe.pkl', 'rb') as f:
    df_loaded = pickle.load(f)
trajs = df_loaded['trajs'].iloc[0]
orig = df_loaded['orig'].iloc[0]
candts = df_loaded['tar_candts'].iloc[0]
rot = df_loaded['rot'].iloc[0]
plot_scene(trajs, rot, candts, orig)