import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.animation import FuncAnimation
from sympy import false


def vec_to_so3(omg:np.ndarray) -> np.ndarray:
    w = np.asarray(omg, dtype=float).reshape(3)
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0]
    ])

def so3_to_vec(so3mat: np.ndarray) -> np.ndarray:
    m = np.asarray(so3mat, dtype=float)
    return np.array([m[2,1], m[0,2], m[1,0]])

def matrix_exp3(so3mat: np.ndarray) -> np.ndarray:
    "罗德里格斯公式"
    omg_theta = so3_to_vec(so3mat)
    theta = np.linalg.norm(omg_theta)
    I = np.eye(3)

    if theta < 1e-7:
        return I + so3mat + 0.5 * so3mat @ so3mat

    w_hat_mat = so3mat / theta
    w_hat_sq = w_hat_mat @ w_hat_mat
    return I + np.sin(theta) * w_hat_mat + (1.0 - np.cos(theta)) * w_hat_sq

def matrix_log3(R: np.ndarray) ->np.ndarray:
    R = np.asarray(R, dtype=float)
    acos_arg = np.clip(0.5 * (np.trace(R)- 1.0), -1.0, 1.0)

    if acos_arg >= 1.0 - 1e-7:
        return np.zeros((3, 3))
    if acos_arg <= -1.0 + 1e-7:
        if 1.0 + R[2,2] > 1e-7:
            omg = (1.0 / np.sqrt(2.0 * (1.0 + R[2, 2]))) * np.array([R[0, 2], R[1, 2], 1.0 + R[2, 2]])
        elif 1.0 + R[1,1] > 1e-7:
            omg = (1.0 / np.sqrt(2.0 * (1.0 + R[1, 1]))) * np.array([R[0, 1], 1.0 + R[1, 1], R[2, 1]])
        else:
            omg = (1.0 / np.sqrt(2.0 * (1.0 + R[0, 0]))) * np.array([1.0 + R[0, 0], R[1, 0], R[2, 0]])
        return vec_to_so3(np.pi * omg)

    theta = np.arccos(acos_arg)
    return (theta / (2.0 * np.sin(theta))) * (R - R.T)

def vec_to_se3(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=float).reshape(6)
    se3mat = np.zeros((4, 4))
    se3mat[:3,:3] = vec_to_so3(V[:3])
    se3mat[:3,3] = V[3:]
    return se3mat

def se3_to_vec(se3mat: np.ndarray) -> np.ndarray:
    m = np.asarray(se3mat, dtype=float)
    return np.concatenate([so3_to_vec(m[:3, :3]), m[:3, 3]])

def matrix_exp6(se3mat: np.ndarray) -> np.ndarray:
    se3mat = np.asarray(se3mat, dtype=float)
    omg_theta = so3_to_vec(se3mat[:3, :3])
    theta = np.linalg.norm(omg_theta)
    v_theta = se3mat[:3, 3]
    T = np.eye(4)

    if theta < 1e-7:
        T[:3, :3] = matrix_exp3(se3mat[:3, :3])
        T[:3, 3] = v_theta
        return T

    w_hat_matrix = se3mat[:3, :3] / theta
    w_hat_sq = w_hat_matrix @ w_hat_matrix
    R = matrix_exp3(se3mat[:3, :3])
    T[:3, :3] = R
    T[:3, 3] = (np.eye(3) * theta + (1.0 - np.cos(theta)) * w_hat_matrix + (theta - np.sin(theta)) * w_hat_sq) @ v_theta / theta
    return T

def matrix_log6(T :np.ndarray) -> np.ndarray:
    T = np.asarray(T,dtype=float)
    R = T[:3, :3]
    P = T[:3, 3]
    omg_mat= matrix_log3(R)
    omg_vec = so3_to_vec(omg_mat)
    theta = np.linalg.norm(omg_vec)

    se3mat = np.zeros((4,4))
    if theta < 1e-7:
        se3mat[:3, 3] = P
        return se3mat

    w_hat_mat = omg_mat / theta
    w_hat_sq = w_hat_mat @ w_hat_mat
    cot_half = 1.0 / np.tan(0.5 * theta)
    G_bar_inv = (
            np.eye(3)
            - 0.5 * theta * w_hat_mat
            + (1.0 - 0.5 * theta * cot_half) * w_hat_sq
    )
    se3mat[:3, :3] = omg_mat
    se3mat[:3, 3] = G_bar_inv @ P
    return se3mat

def adjoint(T:np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[:3,:3]
    p = T[:3,3]

    Ad_T = np.zeros((6, 6))
    Ad_T[:3, :3] = R
    Ad_T[3:, :3] = vec_to_so3(p) @ R
    Ad_T[3:, 3:] = R
    return Ad_T

def trans_inv(T:np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R_T = T[:3, :3].T
    p = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_T
    T_inv[:3, 3] = -R_T @ p
    return T_inv

def transform_wrench(T_ab: np.ndarray, F_b: np.ndarray) -> np.ndarray:
    T_ba = trans_inv(T_ab)
    F_a = adjoint(T_ba).T @ np.asarray(F_b, dtype=float).reshape(6)
    return F_a

def screw_from_axis_point(w: np.ndarray, q: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    w = w / np.linalg.norm(w)
    q = np.asarray(q, dtype=float)
    v = -np.cross(w, q)
    return np.concatenate([w, v])

def fkin_space(M: np.ndarray, Slist: list[np.ndarray], thetalist: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    thetas = np.asarray(thetalist, dtype=float).reshape(-1)

    if len(Slist) != len(thetas):
        raise ValueError("Slist 与 thetalist 的长度必须一致")

    T = np.eye(4)

    for S_i, th_i in zip(Slist, thetas):
        T = T @ matrix_exp6(vec_to_se3(np.asarray(S_i,dtype=float) * th_i))

    return T @ M

def fkin_body(M: np.ndarray, Blist: list[np.ndarray], thetalist: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    thetas = np.asarray(thetalist, dtype=float).reshape(-1)

    if len(thetas) != len(Blist):
        raise ValueError ("Blist 与 thetalist 的长度必须一致")

    T = np.eye(4)

    for B_i, th_i in zip(Blist, thetas):
        T = T @ matrix_exp6(vec_to_se3(np.asarray(B_i, dtype=float) * th_i))

    return M @ T

def screws_space_to_body(Slist: list[np.ndarray], M: np.ndarray) -> list[np.ndarray]:
    M = np.asarray(M, dtype=float)
    Ad_invM = adjoint(trans_inv(M))

    return [Ad_invM @ np.asarray(S_i, dtype=float).reshape(6) for S_i in Slist]

def jacobian_space(Slist: list[np.ndarray], thetalist: np.ndarray) -> np.ndarray:
    thetas = np.asarray(thetalist, dtype=float).reshape(-1)

    if len(Slist) != len(thetas):
        raise ValueError ("Slist 与 thetalist 的长度必须一致")

    n = len(Slist)
    J_s = np.zeros((6,n))
    J_s[:,0] = np.asarray(Slist[0], dtype=float).reshape(6)
    T = np.eye(4, dtype=float)

    for i in range(1,n):
        T = T @ matrix_exp6(vec_to_se3(np.asarray(Slist[i-1], dtype=float).reshape(6) * thetas[i-1]))
        J_s[:,i] = adjoint(T) @ np.array(Slist[i], dtype=float).reshape(6)

    return J_s

def jacobian_body(Blist: list[np.ndarray], thetalist: np.ndarray) -> np.ndarray:
    thetas = np.asarray(thetalist, dtype=float).reshape(-1)
    n = len(Blist)

    if n != len(thetas):
        raise ValueError ("Blist 与 thetalist 的长度必须一致")

    J_b = np.zeros((6, n),dtype=float)
    T = np.eye(4)
    J_b[:, -1] = np.asarray(Blist[-1], dtype=float).reshape(6)

    for i in range(n-2, -1, -1):
        T = T @ matrix_exp6(vec_to_se3(np.asarray(Blist[i+1], dtype=float).reshape(6) * -thetas[i+1]))
        J_b[:, i] = adjoint(T) @ np.asarray(Blist[i],dtype=float).reshape(6)

    return J_b
# ==========================================
# 2. 第 6 章核心：牛顿-拉夫逊数值逆运动学
# ==========================================

def wrap_to_pi(angles):
    """将关节角度归一化到 [-pi, pi]"""
    return np.arctan2(np.sin(angles), np.cos(angles))

def ikin_body(
        Blist: list[np.ndarray],
        M: np.ndarray,
        T: np.ndarray,
        thetalist0: np.ndarray,
        eomg: float,
        ev: float,
        max_iter: int = 50,
        damping: float = 0.0,
        verbose: bool = False
) -> tuple[np.ndarray, bool]:
    """
    物体坐标系牛顿-拉夫逊数值逆运动学求解器
    :param damping: 阻尼系数 (>0 时启用阻尼最小二乘法，抑制奇异位形附近步长跳变)
    :param verbose: 是否打印迭代过程表
    """
    thetalist = np.asarray(thetalist0, dtype=float).reshape(-1).copy()
    if len(thetalist) != len(Blist):
        raise ValueError("Blist 与 thetalist0 的长度必须一致")

    T = np.asarray(T, dtype=float)
    i = 0
    Tsb = fkin_body(M, Blist, thetalist)
    Vb = se3_to_vec(matrix_log6(trans_inv(Tsb) @ T))
    err = np.linalg.norm(Vb[:3]) > eomg or np.linalg.norm(Vb[3:]) > ev

    if verbose:
        print(f"{'Iter':<5} | {'Theta (rad)':<34} | {'||omg_b||':<12} | {'||v_b||':<12}")
        print("-" * 72)
        print(
            f"{i:<5} | {np.array2string(thetalist, precision=4, suppress_small=True):<34} | "
            f"{np.linalg.norm(Vb[:3]):<12.6e} | {np.linalg.norm(Vb[3:]):<12.6e}"
        )

    while err and i < max_iter:
        Jb = jacobian_body(Blist, thetalist)
        if damping > 0.0:
            JJT = Jb @ Jb.T + (damping ** 2) * np.eye(6)
            dtheta = Jb.T @ np.linalg.solve(JJT, Vb)
        else:
            dtheta = np.linalg.pinv(Jb) @ Vb

        thetalist = wrap_to_pi(thetalist + dtheta)
        i += 1
        Tsb = fkin_body(M, Blist, thetalist)
        Vb = se3_to_vec(matrix_log6(trans_inv(Tsb) @ T))
        err = np.linalg.norm(Vb[:3]) > eomg or np.linalg.norm(Vb[3:]) > ev

        if verbose:
            print(
                f"{i:<5} | {np.array2string(thetalist, precision=4, suppress_small=True):<34} | "
                f"{np.linalg.norm(Vb[:3]):<12.6e} | {np.linalg.norm(Vb[3:]):<12.6e}"
            )

    return thetalist, not err

def run_example_6_1() -> None:
    """复现《现代机器人学》Example 6.1 并打印迭代过程"""
    print("=== Example 6.1：平面 2R 机械臂数值逆运动学 ===")
    L1, L2 = 1.0, 1.0
    M = np.array([
        [1.0, 0.0, 0.0, L1 + L2],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

    Blist = [
        np.array([0.0, 0.0, 1.0, 0.0, L1 + L2, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0, L2, 0.0])
    ]

    theta_true = np.array([np.deg2rad(30.0), np.deg2rad(60.0)])
    T_sd = fkin_body(M, Blist, theta_true)

    thetalist0 = np.array([0.0, np.deg2rad(30.0)])
    eomg = 0.001
    ev = 0.0001

    theta_sol, ok = ikin_body(Blist, M, T_sd, thetalist0, eomg, ev, verbose=True)
    print(f"\n是否收敛: {ok}")
    print(f"求解角度 (deg): {np.round(np.rad2deg(theta_sol), 4)}")
    print(f"参考角度 (deg): {np.round(np.rad2deg(theta_true), 4)}\n")

def simulate_6dof_circle() -> None:
    """扩展到 6-DOF 机械臂：空间圆轨迹连续逆运动学与 3D 动态显示"""
    print("=== 6-DOF 机械臂空间圆轨迹连续逆运动学仿真 ===")
    H1, L1, L2, W1 = 0.15, 0.40, 0.35, 0.10

    M = np.array([
        [1.0, 0.0, 0.0, L1 + L2],
        [0.0, 1.0, 0.0, -W1],
        [0.0, 0.0, 1.0, H1],
        [0.0, 0.0, 0.0, 1.0]
    ])

    Slist = [
        screw_from_axis_point([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        screw_from_axis_point([0.0, 1.0, 0.0], [0.0, 0.0, H1]),
        screw_from_axis_point([0.0, 1.0, 0.0], [L1, 0.0, H1]),
        screw_from_axis_point([0.0, 1.0, 0.0], [L1 + L2, 0.0, H1]),
        screw_from_axis_point([0.0, 0.0, -1.0], [L1 + L2, -W1, H1]),
        screw_from_axis_point([1.0, 0.0, 0.0], [L1 + L2, -W1, H1])
    ]
    Blist = screws_space_to_body(Slist, M)

    num_points = 80
    alphas = np.linspace(0.0, 2.0 * np.pi, num_points)
    center = np.array([0.45, -0.05, 0.30])
    radius = 0.12

    trajectory_T = []
    for alpha in alphas:
        T_des = np.eye(4)
        T_des[:3, 3] = center + np.array([0.0, radius * np.cos(alpha), radius * np.sin(alpha)])
        trajectory_T.append(T_des)

    theta_curr = np.array([0.0, -0.6, 1.2, -0.6, 0.0, 0.0])
    joint_traj = []

    for idx, T_des in enumerate(trajectory_T):
        theta_sol, ok = ikin_body(
            Blist, M, T_des, theta_curr,
            eomg=1e-4, ev=1e-4, max_iter=50, damping=0.01, verbose=False
        )
        if not ok:
            print(f"提示：第 {idx} 个轨迹点未完全达到容差。")
        joint_traj.append(theta_sol)
        theta_curr = theta_sol  # 热启动

    joint_traj = np.asarray(joint_traj)

    M_nodes = [
        np.eye(4),
        np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, H1], [0.0, 0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0, L1], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, H1], [0.0, 0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0, L1 + L2], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, H1], [0.0, 0.0, 0.0, 1.0]]),
        M
    ]
    node_joint_counts = [0, 1, 2, 3, 6]

    def skeleton_points(thetas: np.ndarray) -> np.ndarray:
        pts = []
        T_acc = np.eye(4)
        j_idx = 0
        for target_cnt, M_node in zip(node_joint_counts, M_nodes):
            while j_idx < target_cnt:
                T_acc = T_acc @ matrix_exp6(vec_to_se3(Slist[j_idx] * thetas[j_idx]))
                j_idx += 1
            pts.append((T_acc @ M_node)[:3, 3])
        return np.asarray(pts)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim([-0.1, 0.7])
    ax.set_ylim([-0.4, 0.4])
    ax.set_zlim([0.0, 0.7])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("6-DOF Numerical IK Circle Tracking")

    target_pts = np.asarray([T[:3, 3] for T in trajectory_T])
    ax.plot(target_pts[:, 0], target_pts[:, 1], target_pts[:, 2], "r--", linewidth=1.5, label="Target Circle")

    arm_line, = ax.plot([], [], [], "o-", color="#1f77b4", linewidth=3, markersize=6, label="Links")
    trace_line, = ax.plot([], [], [], "-", color="#2ca02c", linewidth=2, label="Trace")
    ax.legend()

    executed_pts = []

    def update(frame: int):
        pts = skeleton_points(joint_traj[frame])
        arm_line.set_data(pts[:, 0], pts[:, 1])
        arm_line.set_3d_properties(pts[:, 2])

        if frame == 0:
            executed_pts.clear()
        executed_pts.append(pts[-1])
        ep = np.asarray(executed_pts)
        trace_line.set_data(ep[:, 0], ep[:, 1])
        trace_line.set_3d_properties(ep[:, 2])
        return arm_line, trace_line

    ani = FuncAnimation(fig, update, frames=num_points, interval=40, blit=False)
    plt.show()


if __name__ == "__main__":
    run_example_6_1()
    simulate_6dof_circle()