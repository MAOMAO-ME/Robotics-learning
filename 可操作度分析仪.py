import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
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

def compute_statics_torque(J: np.ndarray, Wrench: np.ndarray) -> np.ndarray:
    J = np.asarray(J, dtype=float)
    F = np.asarray(Wrench, dtype=float).reshape(-1)

    if J.ndim != 2:
        raise ValueError(f"J 必须是二维矩阵，当前形状为 {J.shape}")
    if F.shape[0] != J.shape[0]:
        raise ValueError(
            f"广义力维度 F ({F.shape[0]}) 与雅可比行数 J.shape[0] ({J.shape[0]}) 不匹配"
        )

    tau = J.T @ F
    return tau

def jacobian_space_to_body(J_s: np.ndarray, T_sb: np.ndarray) -> np.ndarray:
    J_s = np.asarray(J_s, dtype=float)
    T_sb = np.asarray(T_sb, dtype=float)
    return adjoint(trans_inv(T_sb)) @ J_s

def jacobian_body_to_space(J_b: np.ndarray, T_sb: np.ndarray) -> np.ndarray:
    J_b = np.asarray(J_b, dtype=float)
    T_sb = np.asarray(T_sb, dtype=float)
    return adjoint(T_sb) @ J_b

def ensure_right_handed_basis(U_3x3: np.ndarray) -> np.ndarray:
    """确保 (3, 3) 基矩阵列向量正交且 det(U) = +1（右手系）"""
    U = np.asarray(U_3x3, dtype=float).reshape(3, 3).copy()
    if np.linalg.det(U) < 0.0:
        U[:, -1] *= -1.0
    return U


def compute_subspace_ellipsoid_metrics(J_block: np.ndarray, eps: float = 1e-4):
    """
    针对任意 (3, n) 雅可比子块（如 J_v = J_s[3:6, :] 或 J_w = J_s[0:3, :]），
    计算运动可操作度椭球与对应力/力矩椭球参数。

    返回:
      s_3: (3,) 奇异值 (sigma_1 >= sigma_2 >= sigma_3 >= 0)
      r_wrench: (3,) 力/力矩椭球半轴长 ~ 1 / max(sigma_i, eps)
      U: (3, 3) 右手正交主轴矩阵（各列为主轴方向）
      mu_1: float 奇异值长短轴比（带 eps 防除零）
      mu_2: float sqrt(mu_1)
      mu_3: float Yoshikawa 可操作度 prod(s_3)
    """
    J_block = np.asarray(J_block, dtype=float)
    if J_block.ndim != 2 or J_block.shape[0] != 3:
        raise ValueError(f"J_block 形状必须为 (3, n)，当前为 {J_block.shape}")

    U, s, _ = np.linalg.svd(J_block, full_matrices=True)
    s_3 = np.zeros(3, dtype=float)
    s_3[: min(3, len(s))] = s[: min(3, len(s))]

    U = ensure_right_handed_basis(U)
    r_wrench = np.array([1.0 / max(sig, eps) for sig in s_3], dtype=float)

    sigma_max = float(np.max(s_3))
    sigma_min = float(np.min(s_3))
    mu_1 = 0.0 if sigma_max == 0.0 else sigma_max / max(sigma_min, eps)
    mu_2 = float(np.sqrt(mu_1))
    mu_3 = float(np.prod(s_3))
    return s_3, r_wrench, U, mu_1, mu_2, mu_3


def compute_3d_ellipsoid_metrics(J_s: np.ndarray, eps: float = 1e-4):
    """计算三维线速度可操作度椭球与三维线力椭球参数"""
    J_s = np.asarray(J_s, dtype=float)
    if J_s.ndim != 2 or J_s.shape[0] < 6:
        raise ValueError(f"J_s 形状必须为 (6, n)，当前为 {J_s.shape}")

    J_v = J_s[3:6, :]
    return compute_subspace_ellipsoid_metrics(J_v, eps=eps)


def compute_3d_angular_ellipsoid_metrics(J_s: np.ndarray, eps: float = 1e-4):
    """计算三维角速度可操作度椭球与三维力矩椭球参数"""
    J_s = np.asarray(J_s, dtype=float)
    if J_s.ndim != 2 or J_s.shape[0] < 6:
        raise ValueError(f"J_s 形状必须为 (6, n)，当前为 {J_s.shape}")

    J_w = J_s[0:3, :]
    return compute_subspace_ellipsoid_metrics(J_w, eps=eps)


def build_ellipsoid_surface(
    center: np.ndarray,
    radii: np.ndarray,
    axes_U: np.ndarray,
    scale: float = 0.12,
    n_u: int = 28,
    n_v: int = 16,
):
    """根据中心点、三轴半径和主轴旋转矩阵 U 生成 3D 椭球网格坐标 (X, Y, Z)"""
    center_vec = np.asarray(center, dtype=float).reshape(3, 1)
    radii_vec = np.asarray(radii, dtype=float).reshape(3, 1)
    U = np.asarray(axes_U, dtype=float)

    if U.shape != (3, 3):
        raise ValueError(f"axes_U 形状必须为 (3, 3)，当前为 {U.shape}")
    if scale < 0.0:
        raise ValueError("scale 不能为负数")

    u = np.linspace(0.0, 2.0 * np.pi, n_u)
    v = np.linspace(0.0, np.pi, n_v)
    uu, vv = np.meshgrid(u, v)

    sphere = np.vstack([
        np.cos(uu).ravel() * np.sin(vv).ravel(),
        np.sin(uu).ravel() * np.sin(vv).ravel(),
        np.cos(vv).ravel(),
    ])

    scaled_sphere = (radii_vec * scale) * sphere
    world_pts = (U @ scaled_sphere) + center_vec

    shape_2d = uu.shape
    return (
        world_pts[0].reshape(shape_2d),
        world_pts[1].reshape(shape_2d),
        world_pts[2].reshape(shape_2d),
    )


# ==========================================
# 3. 平面 2R 静力学验证（10N 负载 + 奇异点）
# ==========================================

def build_planar_2r_model(L1: float = 0.5, L2: float = 0.5):
    """构建 xy 平面 2R 机械臂（绕 z 轴旋转）"""
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([L1, 0.0, 0.0])
    p2 = np.array([L1 + L2, 0.0, 0.0])

    S1 = screw_from_axis_point([0.0, 0.0, 1.0], p0)
    S2 = screw_from_axis_point([0.0, 0.0, 1.0], p1)
    S_list = [S1, S2]

    M = np.eye(4)
    M[:3, 3] = p2
    B_list = screws_space_to_body(S_list, M)
    return M, S_list, B_list


def verify_planar_2r_statics(weight_N: float = 10.0):
    """对比奇异位形与非奇异位形下，末端拎 10N 重物时的电机力矩与奇异值"""
    M, S_list, B_list = build_planar_2r_model(0.5, 0.5)
    wrench_s = np.array([0.0, 0.0, 0.0, 0.0, -weight_N, 0.0])

    configs = {
        "完全伸直（奇异点） [0.0, 0.0]": np.array([0.0, 0.0]),
        "一般位形（非奇异） [0.5, 0.9]": np.array([0.5, 0.9]),
    }

    print("=== 平面 2R 静力学与可操作度验证（10N 垂直向下负载）===")
    for name, th in configs.items():
        T_ee = fkin_space(M, S_list, th)
        J_s = jacobian_space(S_list, th)
        J_b = jacobian_body(B_list, th)

        assert np.allclose(jacobian_body_to_space(J_b, T_ee), J_s, atol=1e-10)
        assert np.allclose(jacobian_space_to_body(J_s, T_ee), J_b, atol=1e-10)

        tau = compute_statics_torque(J_s, wrench_s)
        s_vel, r_force, _, mu_1, mu_2, mu_3 = compute_3d_ellipsoid_metrics(J_s, eps=1e-4)
        print(f"\n位形: {name}")
        print(f"  末端位置: ({T_ee[0, 3]:.3f}, {T_ee[1, 3]:.3f}, {T_ee[2, 3]:.3f})")
        print(f"  电机力矩 tau: [tau1={tau[0]:.3f}, tau2={tau[1]:.3f}] N*m")
        print(
            f"  线速度奇异值 sigma_v: {np.round(s_vel, 4)} | "
            f"mu_3(prod)={mu_3:.6f} | mu_1(ratio)={mu_1:.2f} | mu_2={mu_2:.2f}"
        )
        print(f"  线力椭球半轴 r_f (裁剪前): {np.round(r_force, 2)}")


# ==========================================
# 4. 3D 机械臂交互分析仪（支持切换线/角椭球）
# ==========================================

def build_ur5_model():
    """构建标准 UR5 空间旋量模型（单位：米、弧度）"""
    # 典型 UR5 几何尺寸（m）
    L1 = 0.425   # 上臂长 a2
    L2 = 0.392   # 前臂长 a3
    W1 = 0.13585 - 0.1197 + 0.093  # 腕部偏置近似
    W2 = 0.09465
    H1 = 0.08916

    # 各关节轴线方向 w 与轴线上一点 q（零位 q = 0）
    axes = [
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, H1])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, H1])),
        (np.array([0.0, 1.0, 0.0]), np.array([L1, 0.0, H1])),
        (np.array([0.0, 1.0, 0.0]), np.array([L1 + L2, 0.0, H1])),
        (np.array([0.0, 0.0, -1.0]), np.array([L1 + L2, W1, H1])),
        (np.array([0.0, 1.0, 0.0]), np.array([L1 + L2, W1, H1 - W2])),
    ]

    S_list = [screw_from_axis_point(w, q) for w, q in axes]

    # 零位末端位姿 M（4x4）
    M = np.array([
        [-1.0,  0.0, 0.0, L1 + L2],
        [ 0.0,  0.0, 1.0, W1 + 0.0823],
        [ 0.0,  1.0, 0.0, H1 - W2],
        [ 0.0,  0.0, 0.0, 1.0],
    ], dtype=float)

    B_list = screws_space_to_body(S_list, M)

    # 骨架绘图用的零位关键点（与 get_skeleton_pts 中 joint_counts 对应）
    zero_points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, H1]),
        np.array([0.0, 0.0, H1]),
        np.array([L1, 0.0, H1]),
        np.array([L1, 0.0, H1]),
        np.array([L1 + L2, 0.0, H1]),
        np.array([L1 + L2, W1, H1]),
        np.array([L1 + L2, W1, H1 - W2]),
        M[:3, 3].copy(),
    ]

    return zero_points, M, S_list, B_list

def run_3d_manipulability_analyzer():
    zero_points, M, S_list, B_list = build_ur5_model()
    n_joints = len(S_list)
    init_thetas = np.array([0.3, -0.6, 0.9, -0.4, 0.5, 0.0])

    fig = plt.figure(figsize=(9.5, 8.2))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(left=0.08, bottom=0.34, right=0.78, top=0.92)

    reach = 0.425 + 0.392 + 0.18
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_zlim(-0.2, reach)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    title_text = ax.set_title("", fontsize=10)

    (arm_line,) = ax.plot([], [], [], "-o", lw=3, markersize=6, color="#1f77b4", label="UR5 Skeleton")
    (ee_pt,) = ax.plot([], [], [], "o", markersize=8, color="#111111", label="End-Effector")
    ax.legend(loc="upper left")

    vel_surf = [None]
    wrench_surf = [None]

    sliders = []
    for idx in range(n_joints):
        ax_sl = fig.add_axes([0.16, 0.24 - idx * 0.036, 0.56, 0.022])
        sliders.append(Slider(ax=ax_sl, label=f"q{idx+1}", valmin=-np.pi, valmax=np.pi, valinit=init_thetas[idx]))

    ax_mode = fig.add_axes([0.80, 0.62, 0.18, 0.16])
    radio_mode = RadioButtons(ax_mode, ("Linear (v/f)", "Angular (w/m)"))

    btn_loop = Button(fig.add_axes([0.80, 0.48, 0.16, 0.05]), "Loop: OFF")
    btn_reset = Button(fig.add_axes([0.80, 0.41, 0.16, 0.05]), "Reset q")

    is_looping = [False]
    phase = [0.0]
    updating_from_anim = [False]

    def get_skeleton_pts(th):
        T_joints = [matrix_exp6(vec_to_se3(S * t)) for S, t in zip(S_list, th)]
        joint_counts = [0, 1, 1, 2, 2, 3, 3, 5, 6]
        pts = np.zeros((len(zero_points), 3), dtype=float)
        for idx, p0 in enumerate(zero_points):
            k = min(joint_counts[idx], len(T_joints))
            T_cum = np.eye(4)
            for j in range(k):
                T_cum = T_cum @ T_joints[j]
            pts[idx] = (T_cum @ np.append(p0, 1.0))[:3]
        return pts

    def update(val=None):
        th = np.array([s.val for s in sliders], dtype=float)
        pts = get_skeleton_pts(th)
        T_ee = fkin_space(M, S_list, th)
        p_ee = T_ee[:3, 3]

        J_s = jacobian_space(S_list, th)
        J_b = jacobian_body(B_list, th)
        assert np.allclose(jacobian_body_to_space(J_b, T_ee), J_s, atol=1e-10)

        if radio_mode.value_selected.startswith("Linear"):
            s_mot, r_wr, U_ax, mu_1, _, mu_3 = compute_3d_ellipsoid_metrics(J_s, eps=1e-3)
            mot_scale, wr_scale = 0.22, 0.04
            label_prefix = "Linear"
        else:
            s_mot, r_wr, U_ax, mu_1, _, mu_3 = compute_3d_angular_ellipsoid_metrics(J_s, eps=1e-3)
            mot_scale, wr_scale = 0.16, 0.04
            label_prefix = "Angular"

        r_wr_vis = np.clip(r_wr, 0.0, 2.0)

        Xm, Ym, Zm = build_ellipsoid_surface(p_ee, s_mot, U_ax, scale=mot_scale)
        Xw, Yw, Zw = build_ellipsoid_surface(p_ee, r_wr_vis, U_ax, scale=wr_scale)

        arm_line.set_data(pts[:, 0], pts[:, 1])
        arm_line.set_3d_properties(pts[:, 2])
        ee_pt.set_data([p_ee[0]], [p_ee[1]])
        ee_pt.set_3d_properties([p_ee[2]])

        if vel_surf[0] is not None:
            vel_surf[0].remove()
        if wrench_surf[0] is not None:
            wrench_surf[0].remove()

        vel_surf[0] = ax.plot_surface(Xm, Ym, Zm, color="#d62728", alpha=0.25, edgecolor="none")
        wrench_surf[0] = ax.plot_surface(Xw, Yw, Zw, color="#2ca02c", alpha=0.20, edgecolor="none")

        cond_str = f"{mu_1:.1f}" if mu_1 > 0 else "INF"
        title_text.set_text(
            f"[{label_prefix}] sigma={np.round(s_mot, 3)} | mu={mu_3:.4f} | ratio={cond_str}"
        )
        fig.canvas.draw_idle()

    def on_slider(val):
        if not updating_from_anim[0]:
            update()

    for sl in sliders:
        sl.on_changed(on_slider)

    radio_mode.on_clicked(lambda label: update())

    def toggle_loop(event):
        is_looping[0] = not is_looping[0]
        btn_loop.label.set_text("Loop: ON" if is_looping[0] else "Loop: OFF")
        fig.canvas.draw_idle()

    def reset_q(event):
        updating_from_anim[0] = True
        try:
            for i, sl in enumerate(sliders):
                sl.set_val(init_thetas[i])
        finally:
            updating_from_anim[0] = False
        update()

    btn_loop.on_clicked(toggle_loop)
    btn_reset.on_clicked(reset_q)

    def anim_step(frame):
        if not is_looping[0]:
            return arm_line, ee_pt
        phase[0] += 0.05
        t_vec = np.array([0.8 * np.sin(phase[0] + 0.7 * i) for i in range(n_joints)], dtype=float)
        updating_from_anim[0] = True
        try:
            for i, sl in enumerate(sliders):
                sl.set_val(t_vec[i])
        finally:
            updating_from_anim[0] = False
        update()
        return arm_line, ee_pt

    ani = FuncAnimation(fig, anim_step, interval=40, blit=False, cache_frame_data=False)
    update()
    plt.show()


if __name__ == "__main__":
    verify_planar_2r_statics(weight_N=10.0)
    run_3d_manipulability_analyzer()