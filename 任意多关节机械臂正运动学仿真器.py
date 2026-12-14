import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation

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

def compute_skeleton_points(
    thetas: np.ndarray,
    S_list: list[np.ndarray],
    zero_points: list[np.ndarray],
) -> np.ndarray:
    thetas = np.asarray(thetas, dtype=float)
    pts = np.zeros((len(zero_points), 3), dtype=float)

    # 先预计算每个关节对应的变换矩阵 T_i = exp([S_i] * theta_i)
    T_joints = [matrix_exp6(vec_to_se3(S * th)) for S, th in zip(S_list, thetas)] #列表推导式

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

def build_ur5_model():
    """构建 6R UR5 机械臂的零位骨架节点、零位末端矩阵 M 与空间/物体螺旋轴"""
    H1, H2 = 0.089, 0.095
    W1, W2 = 0.109, 0.082
    L1, L2 = 0.425, 0.392

    zero_points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, H1]),
        np.array([0.0, W1, H1]),
        np.array([L1, W1, H1]),
        np.array([L1, 0.0, H1]),
        np.array([L1 + L2, 0.0, H1]),
        np.array([L1 + L2, W1 - W2, H1]),
        np.array([L1 + L2, W1 - W2, H1 - H2]),
        np.array([L1 + L2, 0.0, H1 - H2]),
    ]

    S1 = screw_from_axis_point([0.0, 0.0, 1.0], zero_points[1])
    S2 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[1])
    S3 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[3])
    S4 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[6])
    S5 = screw_from_axis_point([0.0, 0.0, -1.0], zero_points[6])
    S6 = screw_from_axis_point([0.0, 1.0, 0.0], zero_points[7])
    S_list = [S1, S2, S3, S4, S5, S6]

    M = np.eye(4)
    M[:3, 3] = zero_points[-1]
    B_list = screws_space_to_body(S_list, M)

    return zero_points, M, S_list, B_list

def verify_fkin_equivalence(M: np.ndarray, S_list: list[np.ndarray], B_list: list[np.ndarray]):
    """在多组关节角下验证 fkin_space 与 fkin_body 输出是否一致"""
    test_configs = [
        np.zeros(6),
        np.array([np.pi / 4, -np.pi / 6, np.pi / 3, -np.pi / 4, np.pi / 2, -np.pi / 3]),
        np.array([-0.7, 0.4, -1.1, 0.8, -0.5, 1.2]),
    ]
    print("=== 验证 fkin_space 与 fkin_body 一致性 ===")
    for idx, th in enumerate(test_configs):
        T_s = fkin_space(M, S_list, th)
        T_b = fkin_body(M, B_list, th)
        err = np.linalg.norm(T_s - T_b, ord="fro")
        print(f"测试组 {idx + 1}: Frobenius 范数误差 ||T_space - T_body||_F = {err:.3e}")
        assert np.allclose(T_s, T_b, atol=1e-12), "空间形式与物体形式结果不一致！"

    sample_T = fkin_space(M, S_list, test_configs[1])
    print("\n测试组 2 末端位姿矩阵 T_space:\n", np.round(sample_T, 4))

def run_arm_simulator():
    zero_points, M, S_list, B_list = build_ur5_model()
    verify_fkin_equivalence(M, S_list, B_list)

    n_joints = len(S_list)
    init_thetas = np.zeros(n_joints)
    pts = compute_skeleton_points(init_thetas, S_list, zero_points)
    T_init = fkin_space(M, S_list, init_thetas)

    fig = plt.figure(figsize=(8.5, 8))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(left=0.1, bottom=0.35, right=0.95, top=0.92)

    (line,) = ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", lw=3, markersize=7, color="#1f77b4", label="Link Skeleton")
    (ee_pt,) = ax.plot([T_init[0, 3]], [T_init[1, 3]], [T_init[2, 3]], "o", markersize=9, color="#d62728", label="End-Effector")

    reach = 0.425 + 0.392 + 0.15
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_zlim(-0.2, reach)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    title_text = ax.set_title(f"3D Arm Skeleton Simulator (PoE) | EE: ({T_init[0, 3]:.3f}, {T_init[1, 3]:.3f}, {T_init[2, 3]:.3f})")
    ax.legend(loc="upper left")

    sliders = []
    for idx in range(n_joints):
        ax_slider = fig.add_axes([0.2, 0.24 - idx * 0.036, 0.62, 0.024])
        sliders.append(Slider(ax=ax_slider, label=f"theta_{idx+1} (rad)", valmin=-np.pi, valmax=np.pi, valinit=init_thetas[idx]))

    is_looping = [False]
    phase = [0.0]
    updating_from_anim = [False]

    def update_plot(thetas_val, redraw=True):
        new_pts = compute_skeleton_points(thetas_val, S_list, zero_points)
        T_s = fkin_space(M, S_list, thetas_val)
        T_b = fkin_body(M, B_list, thetas_val)
        err = np.linalg.norm(T_s - T_b, ord="fro")

        line.set_data(new_pts[:, 0], new_pts[:, 1])
        line.set_3d_properties(new_pts[:, 2])
        ee_pt.set_data([T_s[0, 3]], [T_s[1, 3]])
        ee_pt.set_3d_properties([T_s[2, 3]])
        title_text.set_text(f"EE: ({T_s[0, 3]:.3f}, {T_s[1, 3]:.3f}, {T_s[2, 3]:.3f}) | |Ts-Tb|: {err:.1e}")
        if redraw:
            fig.canvas.draw_idle()

    def on_slider_change(val):
        if not updating_from_anim[0]:
            update_plot(np.array([s.val for s in sliders], dtype=float))

    for sl in sliders:
        sl.on_changed(on_slider_change)

    btn_loop = Button(plt.axes([0.8, 0.02, 0.14, 0.04]), "Loop: OFF")

    def toggle_loop(event):
        is_looping[0] = not is_looping[0]
        btn_loop.label.set_text("Loop: ON" if is_looping[0] else "Loop: OFF")
        fig.canvas.draw_idle()

    btn_loop.on_clicked(toggle_loop)

    def anim_step(frame):
        if not is_looping[0]:
            return line, ee_pt
        phase[0] += 0.05
        t_vec = np.array([0.8 * np.sin(phase[0] + 0.7 * i) for i in range(n_joints)], dtype=float)
        updating_from_anim[0] = True
        try:
            for i, sl in enumerate(sliders):
                sl.set_val(t_vec[i])
        finally:
            updating_from_anim[0] = False
        update_plot(t_vec)
        return line, ee_pt

    ani = FuncAnimation(fig, anim_step, interval=40, blit=False, cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    run_arm_simulator()

