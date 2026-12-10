def grubler_dof_calculator(N, J, joint_dofs, is_planar=True):
    """
    计算机构的自由度 (Grübler 公式)

    参数:
        N (int): 连杆数量 (包含固定基座)
        J (int): 关节数量
        joint_dofs (list): 包含每个关节自由度的列表，长度应等于 J
        is_planar (bool): True 代表平面机构 (m=3)，False 代表空间机构 (m=6)
    """
    # 检查输入的关节列表长度是否与关节总数 J 一致
    if len(joint_dofs) != J:
        print(f"错误：你声明了 {J} 个关节，但只提供了 {len(joint_dofs)} 个关节的自由度！")
        return None

    # 根据机构类型确定 m 值
    m = 3 if is_planar else 6
    space_type = "平面机构 (m=3)" if is_planar else "空间机构 (m=6)"

    # 套用 Grübler 公式
    dof = m * (N - 1 - J) + sum(joint_dofs)

    print(f"--- 分析结果 [{space_type}] ---")
    print(f"连杆数 N = {N} (含基座), 关节数 J = {J}, 各关节自由度 = {joint_dofs}")
    print(f"计算得出总自由度 DoF = {dof}\n")
    return dof


# ================= 测试案例 =================
if __name__ == "__main__":
    # 案例 1：平面四杆机构 (4个连杆，4个转动副，每个转动副自由度为1)
    grubler_dof_calculator(N=4, J=4, joint_dofs=[1, 1, 1, 1], is_planar=True)

    # 案例 2：平面 3R 机械臂 (基座+3个连杆共4个连杆，3个转动副)
    grubler_dof_calculator(N=4, J=3, joint_dofs=[1, 1, 1], is_planar=True)

    # 案例 3：空间 6 轴工业机械臂 (基座+6个连杆共7个连杆，6个转动副)
    grubler_dof_calculator(N=7, J=6, joint_dofs=[1, 1, 1, 1, 1, 1], is_planar=False)


import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体，防止画图时中文变成方框 (如果报错可注释掉这两行，改用英文标题)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_2r_workspace(L1, L2, num_samples=10000, ax=None):
    """
    使用蒙特卡洛法绘制平面 2R 机械臂的工作空间
    """
    # 1. 随机生成 10,000 组关节角，范围在 [-pi, pi] (-180度 到 180度) 之间
    theta1 = np.random.uniform(-np.pi, np.pi, num_samples)
    theta2 = np.random.uniform(-np.pi, np.pi, num_samples)

    # 2. 正运动学公式计算末端 (x, y) 坐标
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)

    # 3. 绘图
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # s=1 控制点的大小，alpha=0.3 控制透明度（点越密集颜色越深）
    ax.scatter(x, y, s=1, color='royalblue', alpha=0.3)

    # 画出基座原点 (0,0)
    ax.plot(0, 0, 'ro', markersize=8, label='基座 (0,0)')

    # 设置图形属性
    max_reach = L1 + L2 + 0.5
    ax.set_xlim(-max_reach, max_reach)
    ax.set_ylim(-max_reach, max_reach)
    ax.set_aspect('equal')  # 保证 x 轴和 y 轴比例 1:1，这样圆才不会变成椭圆
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title(f'2R 机械臂工作空间 (L1={L1}, L2={L2})')
    ax.set_xlabel('X 坐标')
    ax.set_ylabel('Y 坐标')
    ax.legend(loc='upper right')


# ================= 运行并对比两种情况 =================
if __name__ == "__main__":
    # 创建一个包含 1行2列 子图的画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    # 情况 1：L1 = L2 = 2.0 (应该形成一个实心圆盘)
    plot_2r_workspace(L1=2.0, L2=2.0, num_samples=15000, ax=ax1)

    # 情况 2：L1 = 3.0, L2 = 1.0 (应该形成一个空心圆环，中间有个半径为 |3-1|=2 的盲区)
    plot_2r_workspace(L1=3.0, L2=1.0, num_samples=15000, ax=ax2)

    plt.tight_layout()
    plt.show()