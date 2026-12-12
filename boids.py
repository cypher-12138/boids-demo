# -*- coding: utf-8 -*-
"""
boids.py —— Craig Reynolds (1987) 鸟群模型的最小可运行实现

每只鸟(boid)只知道两件事: 自己的位置、自己的速度。
每一帧它做三件事:
    (1) 感知: 找出感知半径内的邻居, 算出两两的相对位置和距离
    (2) 决策: 按分离 / 对齐 / 聚合三条规则算出转向力
    (3) 积分: 力 -> 速度 -> 位置, 并限制最大速度和最大转向力

运行:
    python boids.py                      # 打开实时动画窗口
    python boids.py --save boids.gif     # 不弹窗, 直接导出 GIF
    python boids.py --save boids.gif --still frame.png   # 顺带存一张静帧
可选参数: --boids 200 --frames 360 --fps 30 --seed 7
"""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np

import matplotlib

# 保存 GIF 时用不带界面的 Agg 后端, 保证在无显示环境 / 服务器上也能跑
if "--save" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ============================================================================
# 1. 参数区: 想调手感, 改这里就够了
# ============================================================================
WORLD_W, WORLD_H = 960.0, 600.0   # 世界尺寸(为了和 matplotlib 的像素画布对应, 用像素当单位)
N_BOIDS = 200                     # 鸟的数量

PERCEPTION = 95.0                 # 感知半径: 超过这个距离的鸟看不见, 不参与对齐/聚合
SEPARATION_R = 36.0               # 分离半径: 小于这个距离就产生排斥(应明显小于感知半径)

MAX_SPEED = 160.0                 # 最大速度 (像素/秒)
MAX_FORCE = 260.0                 # 最大转向力 (像素/秒^2), 决定了转弯的"灵活度"

W_SEP, W_ALI, W_COH = 2.0, 1.0, 0.5   # 三条规则的权重(分离最重要, 否则群会挤成一坨)

DT = 1 / 30.0                     # 每帧前进的物理时间(秒); 固定步长让行为可复现
MARGIN = 110.0                    # 软边界: 距离画面边缘多少像素开始往回推
BOUNDARY_GAIN = 5.0               # 边界力增益
BOUNDARY_MAX = 1.6 * MAX_FORCE    # 边界力的上限(比普通转向力大一些, 保证能被墙推回来)

ARROW_T = 0.18                    # 箭头长度 = 速度 * ARROW_T (秒), 纯视觉参数
BG = "#080c18"


# ============================================================================
# 2. 核心: Flock 类, 持有所有鸟的状态(位置 + 速度)
# ============================================================================
class Flock:
    """一个鸟群 = 一个 (N, 2) 的位置数组 + 一个 (N, 2) 的速度数组。

    全部用 numpy 向量化, 所以 200 只鸟每帧只需要几次数组运算,
    没有 Python 循环 —— 这是这类粒子系统能实时跑起来的关键。
    """

    def __init__(self, n: int = N_BOIDS, w: float = WORLD_W, h: float = WORLD_H, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n, self.w, self.h = n, w, h
        # 位置: 均匀撒在画面内
        self.pos = rng.uniform([0.0, 0.0], [w, h], size=(n, 2))
        # 速度: 随机朝向 + 0.6~1.0 倍最大速度, 避免一开始就完全同步(起手就是有序的就没意思了)
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        spd = rng.uniform(0.6, 1.0, n) * MAX_SPEED
        self.vel = np.column_stack([np.cos(ang), np.sin(ang)]) * spd[:, None]

    # ---------------- 2.1 感知 ----------------
    def _pairwise(self):
        """一次算出所有 (i, j) 的相对位置 d 和距离 dist, 形状都是 (N, N)。

        d[i, j]    = pos[i] - pos[j]   -> 从 j 指向 i 的向量(指向"我"这一侧)
        dist[i, j] = |d[i, j]|
        对角线(自己和自己)手动设成 inf, 这样后面所有 "< 半径" 的判断都会自动排除自己。
        复杂度 O(N^2): N=200 时是 4 万个距离, 完全够用;
        真要上万只, 就得换成"空间网格分桶"来把邻居查询降到 O(N·k)。
        """
        d = self.pos[:, None, :] - self.pos[None, :, :]          # (N, N, 2)
        dist = np.sqrt((d * d).sum(axis=-1))                     # (N, N)
        np.fill_diagonal(dist, np.inf)
        return d, dist

    # ---------------- 2.2 决策: 把"期望方向"变成"转向力" ----------------
    @staticmethod
    def _steer(target: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """boids 的核心公式: 力 = 期望速度 - 当前速度, 再限幅。

        target: 每条规则算出来的"我期望往哪飞"(未归一化的向量)
        做法:
            1) 归一化成单位方向, 乘 MAX_SPEED 得到"期望速度"
            2) 期望速度 - 当前速度 = 为了达到那个方向要施加的修正量
            3) 把修正量裁剪到 MAX_FORCE, 防止一步就拐死弯(也防止数值爆炸)
        返回 0 表示这条规则这一帧没有意见(比如视野里一个邻居都没有)。
        """
        mag = np.linalg.norm(target, axis=1, keepdims=True)      # (N, 1)
        unit = target / np.maximum(mag, 1e-9)
        desired = unit * MAX_SPEED
        steer = np.where(mag > 1e-9, desired - vel, 0.0)         # 无邻居 -> 不施加力
        f = np.linalg.norm(steer, axis=1, keepdims=True)
        limited = steer / np.maximum(f, 1e-9) * MAX_FORCE
        return np.where(f > MAX_FORCE, limited, steer)

    # ---------------- 2.3 可选的第 4 条: 软边界 ----------------
    def _boundary(self) -> np.ndarray:
        """严格说这不是三条规则之一, 但工程上必须有: 否则鸟会飞出画面。

        越靠近边缘, 向内推的力越大; 画面中央区域完全不受影响。
        力是"软"的(可能来不及刹住), 所以 step() 末尾还加了一道硬性反弹兜底:
        真碰到墙就把位置夹回边界并翻转速度法向分量。
        另一种等效做法是"环绕(torus)": 从左边出去就从右边进来, 那样连边界力都不用。
        """
        x, y = self.pos[:, 0], self.pos[:, 1]
        ax = np.clip(MARGIN - x, 0, None) - np.clip(x - (self.w - MARGIN), 0, None)
        ay = np.clip(MARGIN - y, 0, None) - np.clip(y - (self.h - MARGIN), 0, None)
        push = np.column_stack([ax, ay]) * BOUNDARY_GAIN
        # 同样限幅: 让鸟在离墙一段距离时就开始平滑转弯, 而不是一头撞上去再被弹开
        mag = np.linalg.norm(push, axis=1, keepdims=True)
        return np.where(mag > BOUNDARY_MAX, push / np.maximum(mag, 1e-9) * BOUNDARY_MAX, push)

    def _clamp_walls(self) -> None:
        """硬边界兜底: 真正越界时把位置夹回边界, 并把法向速度取反(反弹)。"""
        for axis, limit in ((0, self.w), (1, self.h)):
            p = self.pos[:, axis]
            lo, hi = p < 0.0, p > limit
            if lo.any() or hi.any():
                self.vel[lo, axis] = np.abs(self.vel[lo, axis])
                self.vel[hi, axis] = -np.abs(self.vel[hi, axis])
                np.clip(p, 0.0, limit, out=p)

    # ---------------- 2.4 一个时间步 ----------------
    def step(self, dt: float = DT) -> None:
        """感知 -> 三条规则 -> 合成加速度 -> 更新速度和位置。"""
        d, dist = self._pairwise()

        near = dist < PERCEPTION                                 # (N, N) 布尔: 谁是邻居
        cnt = np.maximum(near.sum(axis=1, keepdims=True), 1.0)   # 每只鸟的邻居数(至少按 1 除)

        # ---- 规则 1: 分离 (separation) ----
        # 只考虑比 SEPARATION_R 更近的邻居, 权重按 1/距离 衰减: 越近推得越狠。
        # 距离下限取 6 像素, 防止两只鸟完全重叠时 1/0 爆炸。
        wgt = np.where(dist < SEPARATION_R, 1.0 / np.maximum(dist, 6.0), 0.0)
        sep = (d * wgt[..., None]).sum(axis=1)                   # 所有排斥向量相加 = 远离人群的方向

        # ---- 规则 2: 对齐 (alignment) ----
        # 邻居速度的平均值, 让"我和大家朝一个方向飞"。
        ali = (self.vel[None, :, :] * near[..., None]).sum(axis=1) / cnt

        # ---- 规则 3: 聚合 (cohesion) ----
        # 邻居位置的平均值减去自己 = 指向群体中心的方向。
        center = (self.pos[None, :, :] * near[..., None]).sum(axis=1) / cnt
        coh = center - self.pos

        # ---- 合成加速度: 三条规则的转向力加权相加, 再加边界 ----
        acc = (
            W_SEP * self._steer(sep, self.vel)
            + W_ALI * self._steer(ali, self.vel)
            + W_COH * self._steer(coh, self.vel)
            + self._boundary()
        )

        # ---- 数值积分(半隐式欧拉): v += a·dt, 然后 p += v·dt ----
        self.vel = self.vel + acc * dt
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel = np.where(speed > MAX_SPEED, self.vel / np.maximum(speed, 1e-9) * MAX_SPEED, self.vel)

        self.pos = self.pos + self.vel * dt
        self._clamp_walls()

    # ---------------- 2.5 诊断指标 ----------------
    def polarization(self) -> float:
        """序参量 φ = |平均单位速度|。0 = 完全混乱, 1 = 整齐划一。"""
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        unit = self.vel / np.maximum(speed, 1e-9)
        return float(np.linalg.norm(unit.mean(axis=0)))


# ============================================================================
# 3. 画图: 只用 quiver 一个图元, 每帧改它的位置和箭头长度
# ============================================================================
def build_view(flock: Flock):
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, flock.w)
    ax.set_ylim(0, flock.h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    # 每只鸟一个箭头; pivot="mid" 让箭头绕自身中点旋转, 看起来像"鸟在转身"
    colors = plt.cm.GnBu(np.linspace(0.55, 1.0, flock.n))
    colors = np.random.default_rng(1).permutation(colors)   # 打散, 免得颜色跟初始位置相关
    q = ax.quiver(
        flock.pos[:, 0], flock.pos[:, 1],
        flock.vel[:, 0] * ARROW_T, flock.vel[:, 1] * ARROW_T,
        color=colors, angles="xy", scale_units="xy", scale=1.0,
        width=0.003, headwidth=3.6, headlength=4.4, pivot="mid",
    )
    title = ax.text(0.012 * flock.w, 0.965 * flock.h, "", color="#cfe9ff",
                    fontsize=11, ha="left", va="top")
    return fig, ax, q, title


def make_update(flock: Flock, q, title, substeps: int = 1):
    """返回更新函数: 每个动画帧推进 substeps 个物理步, 然后刷新图元。"""
    state = {"steps": 0}

    def update(_frame):
        for _ in range(substeps):
            flock.step(DT)
            state["steps"] += 1
        t = state["steps"] * DT
        q.set_offsets(flock.pos)                                  # 换位置
        q.set_UVC(flock.vel[:, 0] * ARROW_T, flock.vel[:, 1] * ARROW_T)  # 换朝向
        title.set_text(
            f"boids N={flock.n}   t={t:5.1f}s   polarization={flock.polarization():.2f}"
        )
        return q, title

    return update


# ============================================================================
# 4. 入口: 交互窗口 / 导出 GIF
# ============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Boids 鸟群模拟 (Reynolds 1987)")
    ap.add_argument("--boids", type=int, default=N_BOIDS, help="鸟的数量")
    ap.add_argument("--frames", type=int, default=360, help="导出 GIF 的帧数")
    ap.add_argument("--fps", type=int, default=30, help="动画帧率")
    ap.add_argument("--seed", type=int, default=7, help="随机种子")
    ap.add_argument("--save", type=str, default=None, help="导出 GIF 的路径(不弹窗)")
    ap.add_argument("--still", type=str, default=None, help="额外保存一张最后一帧的 PNG")
    args = ap.parse_args()

    flock = Flock(args.boids, seed=args.seed)
    fig, ax, q, title = build_view(flock)
    update = make_update(flock, q, title)

    if args.save:
        ani = FuncAnimation(fig, update, frames=args.frames, interval=1000 / args.fps, blit=False)
        ani.save(args.save, writer=PillowWriter(fps=args.fps))
        print(f"[ok] GIF -> {args.save}  ({args.frames} 帧, {args.frames / args.fps:.1f}s)")
        if args.still:
            fig.savefig(args.still, facecolor=fig.get_facecolor())
            print(f"[ok] PNG -> {args.still}")
        plt.close(fig)
    else:
        ani = FuncAnimation(fig, update, frames=itertools.count(),
                            interval=1000 / args.fps, blit=False, cache_frame_data=False)
        _ = ani                       # 保持引用, 否则会被垃圾回收
        plt.show()


if __name__ == "__main__":
    main()
