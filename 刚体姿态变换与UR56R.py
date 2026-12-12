import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation

from 官方程序.core import ScrewToAxis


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

def compute_skeleton_points(
    thetas: np.ndarray,
    S_list: list[np.ndarray],
    zero_points: list[np.ndarray],
) -> np.ndarray:
    thetas = np.asarray(thetas, dtype=float)
    pts = np.zeros((len(zero_points), 3), dtype=float)

    # 先预计算每个关节对应的变换矩阵 T_i = exp([S_i] * theta_i)
    T_joints = [matrix_exp6(vec_to_se3(S * th)) for S, th in zip(S_list, thetas)]

    # 每个骨架节点对应的关节变换数量（对应 9 个 zero_points）
    # 可根据你的连杆刚体归属微调对应索引
    joint_counts_per_point = [0, 1, 1, 2, 2, 3, 3, 5, 6]

    for idx, p0 in enumerate(zero_points):
        k = joint_counts_per_point[idx] if idx < len(joint_counts_per_point) else len(T_joints)
        T_cum = np.eye(4)
        for j in range(min(k, len(T_joints))):
            T_cum = T_cum @ T_joints[j]
        p_h = np.append(p0, 1.0)
        pts[idx] = (T_cum @ p_h)[:3]

    return pts

#================================动画演示 使用通用机械臂UR5 6R======================================

def run_arm_simulator():
    H1, H2 = 0.089, 0.095
    W1, W2 = 0.109, 0.082
    L1, L2 = 0.425, 0.392

    # 零位构型下的骨架节点：基座 -> 关节1(肩) -> 关节2(肘) -> 末端
    zero_points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, H1]),
        np.array([0.0, W1, H1]),
        np.array([L1, W1, H1]),
        np.array([L1, 0.0, H1]),
        np.array([L1 +L2, 0.0, H1]),
        np.array([L1 + L2, W1 - W2, H1]),
        np.array([L1 + L2, W1 - W2, H1 - H2]),
        np.array([L1 + L2, 0.0, H1 - H2]),
    ]

    # 各关节螺旋轴（以旋转关节为例：S = [w, -w x q]）
    S1 = screw_from_axis_point([0.0, 0.0, 1.0], zero_points[1])
    S2 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[1])
    S3 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[3])
    S4 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[6])
    S5 = screw_from_axis_point([0.0, 0.0, -1.0], zero_points[6])
    S6 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[7])
    S_list = [S1, S2, S3, S4, S5, S6]
    n_joints = len(S_list)

    init_thetas = np.zeros(n_joints)
    pts = compute_skeleton_points(init_thetas, S_list, zero_points)

    fig = plt.figure(figsize=(8.5, 8))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(left=0.1, bottom=0.35, right=0.95, top=0.92)

    # 骨架线段与关节点
    (line,) = ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],"-o", lw=3, markersize=7, color="#1f77b4", label="Link Skeleton")
    (ee_pt,) = ax.plot([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], "o", markersize=9, color="#d62728", label="End-Effector")

    reach = L1 + L2 + 0.15
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_zlim(-0.2, reach)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D Arm Skeleton Simulator (PoE)")
    ax.legend(loc="upper left")

    # 创建滑块
    sliders = []
    for idx in range(n_joints):
        y_pos = 0.24 - idx * 0.036
        ax_slider = fig.add_axes([0.2, y_pos, 0.62, 0.024])
        sl = Slider(ax=ax_slider, label=f"theta_{idx+1} (rad)", valmin=-np.pi, valmax=np.pi, valinit=init_thetas[idx])
        sliders.append(sl)

    # 循环播放控制
    is_looping = [False]
    phase = [0.0]
    updating_from_anim = [False]

    def update_plot(thetas_val, redraw=True):
        new_pts = compute_skeleton_points(thetas_val, S_list, zero_points)
        line.set_data(new_pts[:, 0], new_pts[:, 1])
        line.set_3d_properties(new_pts[:, 2])
        ee_pt.set_data([new_pts[-1, 0]], [new_pts[-1, 1]])
        ee_pt.set_3d_properties([new_pts[-1, 2]])
        if redraw:
            fig.canvas.draw_idle()

    def on_slider_change(val):
        if updating_from_anim[0]:
            return
        vals = np.array([s.val for s in sliders], dtype=float)
        update_plot(vals, redraw=True)

    for sl in sliders:
        sl.on_changed(on_slider_change)

    # Loop 按钮
    ax_btn = plt.axes([0.8, 0.02, 0.14, 0.04])
    btn_loop = Button(ax_btn, "Loop: OFF")

    def toggle_loop(event):
        is_looping[0] = not is_looping[0]
        btn_loop.label.set_text("Loop: ON" if is_looping[0] else "Loop: OFF")
        fig.canvas.draw_idle()

    btn_loop.on_clicked(toggle_loop)

    def anim_step(frame):
        if not is_looping[0]:
            return line, ee_pt
        phase[0] += 0.05
        # 6 个关节均赋予平滑正弦摆动，长度与 S_list / sliders 保持一致
        t_vec = np.array([
            0.8 * np.sin(phase[0]),
            0.6 * np.sin(phase[0] + 0.7),
            0.8 * np.sin(phase[0] + 1.4),
            0.5 * np.sin(phase[0] + 2.1),
            0.6 * np.sin(phase[0] + 2.8),
            0.7 * np.sin(phase[0] + 3.5),
        ], dtype=float)

        updating_from_anim[0] = True
        try:
            for i, sl in enumerate(sliders):
                sl.set_val(t_vec[i])
        finally:
            updating_from_anim[0] = False

        update_plot(t_vec, redraw=True)
        return line, ee_pt

    ani = FuncAnimation(
        fig,
        anim_step,
        interval=40,
        blit=False,
        cache_frame_data=False,
    )
    plt.show()

if __name__ == "__main__":
    run_arm_simulator()
