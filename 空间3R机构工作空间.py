import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def workspace(L2 , L3 , num_samples = 20000 , ax = None):
    theta1 = np.random.uniform(-np.pi, np.pi, num_samples)
    theta2 = np.random.uniform(-np.pi, np.pi, num_samples)
    theta3 = np.random.uniform(-np.pi, np.pi, num_samples)

    r = L2 * np.cos(theta2) + L3 * np.cos(theta2 + theta3)
    z = L2 * np.sin(theta2) + L3 * np.sin(theta2 + theta3)
    y = r * np.sin(theta1)
    x = r * np.cos(theta1)

    # 计算每个末端点到基座原点的距离，用来突出内外边界层次
    dist = np.sqrt(x ** 2 + y ** 2 + z ** 2)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 1. 绘制工作空间点云（按到原点距离着色）
    sc = ax.scatter(x, y, z, c=dist, cmap='plasma', s=1.5, alpha=0.3)

    # 2. 画一条示例机械臂骨架，帮助理解连杆比例和空间位置
    t1, t2, t3 = 0.6, 0.5, -0.8
    p0 = np.array([0.0, 0.0, 0.0])  # 基座/肩部参考点
    r1 = L2 * np.cos(t2)
    z1 = L2 * np.sin(t2)
    p1 = np.array([r1 * np.cos(t1), r1 * np.sin(t1), z1])  # 肘部关节位置

    r2 = r1 + L3 * np.cos(t2 + t3)
    z2 = z1 + L3 * np.sin(t2 + t3)
    p2 = np.array([r2 * np.cos(t1), r2 * np.sin(t1), z2])  # 末端执行器位置

    arm_pts = np.vstack([p0, p1, p2])
    ax.plot(arm_pts[:, 0], arm_pts[:, 1], arm_pts[:, 2],
            color='black', linewidth=3, marker='o', markersize=6,
            label='示例机械臂位姿')
    ax.scatter([0], [0], [0], color='red', s=80, zorder=10, label='基座原点')

    max_reach = L2 + L3 + 0.5
    ax.set_xlim(-max_reach, max_reach)
    ax.set_ylim(-max_reach, max_reach)
    ax.set_zlim(-max_reach, max_reach)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=25, azim=40)

    ax.set_title(f'空间 3R 工作空间 (L2={L2}, L3={L3})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend(loc='upper left')
    fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08, label='到基座距离')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    workspace(4.0, 2.0)
