# Boids 鸟群模拟

> Craig Reynolds（1987）分布式行为模型的最小可运行实现：**三条局部规则，涌现出一整群鸟**。

![boids demo](boids.gif)

200 只鸟，没有任何中央指挥、没有预设队形，每只鸟只看得见身边几十像素内的邻居，
画面左上的 `polarization` 会从 0.16 一路涨到 0.94 —— 秩序是"长"出来的，不是被安排出来的。

## 特性

- 纯 NumPy 向量化实现，200 只鸟端到端约 59 FPS（模拟 3 ms + 绘制 14 ms）
- 只有一份 265 行的单文件源码，注释齐全，适合当作学习"涌现行为"的入门代码
- 支持实时动画窗口，也能一键导出 GIF（无显示器环境可用）
- 用序参量 `polarization` 实时量化群体的有序程度，能直观看到相变过程
- 多重稳定措施（转向力限幅、速度限幅、软硬两层边界），不会出现鸟群挤成一团或飞出画面

## 快速开始

```bash
pip install -r requirements.txt
```

```bash
python boids.py                        # 打开实时动画窗口
python boids.py --save boids.gif       # 不开窗口，直接导出 GIF
python boids.py --save out.gif --still frame.png   # 顺带导出最后一帧 PNG
```

> 需要 Python 3.9+。依赖只有 `numpy`、`matplotlib`、`Pillow` 三个。
> 导出 GIF 时程序会自动切换到无界面后端 `Agg`，所以在服务器 / 无显示环境里也能跑。

### 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--boids` | `200` | 鸟的数量 |
| `--frames` | `360` | 导出 GIF 的帧数（30 FPS 下 360 帧 = 12 秒） |
| `--fps` | `30` | 动画帧率 |
| `--seed` | `7` | 随机种子，同一种子结果完全可复现 |
| `--save` | 无 | 导出 GIF 的路径；给了它就不弹窗口 |
| `--still` | 无 | 额外把最后一帧存成 PNG |

## 它是怎么工作的

每只鸟（boid = "bird-oid"，鸟状物）只知道两件事：**自己的位置**和**自己的速度**。
每一帧它做三步：感知邻居 → 按三条规则算转向力 → 积分出新位置。

### 三条规则

设 `p_i` 是位置、`v_i` 是速度、`v_max` 是最大速度，邻居集合 `N_i` 指距离小于感知半径的个体：

| 规则 | 直觉 | 期望方向 |
| --- | --- | --- |
| **分离** Separation | 别撞上 | 远离邻居的方向，权重 ∝ 1/距离 |
| **对齐** Alignment | 和大家同向 | 邻居速度的平均值 |
| **聚合** Cohesion | 别掉队 | 邻居位置的平均值 − 自己 |

### 转向力：整个模型的核心一行

```python
期望速度 = 归一化(规则给出的方向) * v_max
转向力   = 期望速度 - 当前速度        # 差多少就补多少
转向力   = clip(转向力, F_max)        # 但一次不能补太多
```

输出的不是"目标位置"，而是作用在速度上的修正量。这个写法天然带惯性、转弯平滑，
并且可以把多条行为按权重叠加 —— 这也是 Reynolds 那套 *steering behaviors* 能推广到
避障、追捕、逃跑等场景的原因。

```
a_i = w_sep · F_sep + w_ali · F_ali + w_coh · F_coh + F_boundary
v_i ← clip(v_i + a_i · dt, v_max)
p_i ← p_i + v_i · dt
```

### 为什么秩序会自己出现

三条规则里的"聚合"和"对齐"都会让邻居趋于一致，而"分离"提供了一个短程排斥，
两者平衡后群体就有了**稳定的内部间距**；大量的局部一致不断向外传播，最终覆盖整个群体。
这个过程和铁磁相变、Vicsek 模型（1995）、Cucker–Smale 模型（2007）描述的是同一套机制，
`polarization` 就是常用的序参量：

```
φ = | (1/N) Σ v_i / |v_i| |
```

`φ ≈ 0` 完全混乱，`φ ≈ 1` 整齐划一。

## 仓库结构

```
.
├── boids.py          # 全部逻辑，265 行，无第三方业务代码
├── boids.gif         # README 顶部的演示动图（960×600 / 15 s / 200 只）
├── requirements.txt  # numpy · matplotlib · Pillow
├── README.md
└── .gitignore
```

## 代码结构

| 位置 | 作用 |
| --- | --- |
| `参数区` | 所有手感参数集中在一处：半径、权重、限速、限力 |
| `Flock.__init__` | 初始化 `(N,2)` 的位置和速度数组，故意让初始状态是混乱的 |
| `Flock._pairwise` | 一次算出所有两两相对位置与距离矩阵，对角线设 `inf` 自动排除自己 |
| `Flock._steer` | 把"期望方向"翻译成限幅后的转向力 |
| `Flock._boundary` | 软边界：靠近边缘时产生回推力，上限略大于普通转向力 |
| `Flock._clamp_walls` | 硬边界兜底：真越界就把位置夹回并反弹法向速度 |
| `Flock.step` | 感知 → 三条规则 → 合成加速度 → 积分 |
| `Flock.polarization` | 序参量，用于 HUD 显示和判断是否已形成 flocking |
| `build_view` / `make_update` | 只用一个 `quiver` 图元，每帧更新位置和箭头朝向，不重建图元 |
| `main` | 命令行入口：实时窗口或导出 GIF |

## 实测：从混乱到有序

固定 `--seed 7 --boids 200`，`polarization` 的变化：

| 时间 | 1 s | 3 s | 5 s | 10 s | 15 s |
| --- | --- | --- | --- | --- | --- |
| φ | 0.16 | 0.44 | 0.77 | 0.94 | 0.93 |

前 5 秒是"抱团"阶段，之后整个鸟群作为一个整体转向、绕开边界，并且内部始终保持着间距。

## 调参指南

| 现象 | 调整 |
| --- | --- |
| 挤成一坨、像个实心球 | 加大 `SEPARATION_R`（36 → 45）或 `W_SEP`（2.0 → 2.6） |
| 迟迟聚不起来 | 加大 `PERCEPTION`，或提高 `W_COH`（0.5 → 0.8） |
| 转弯僵硬、像在滑行 | 提高 `MAX_FORCE`；或降低 `MAX_SPEED` |
| 群体抖动、画面发毛 | 减小 `DT`（配合降低 `MAX_FORCE`），或检查是否去掉了限幅 |
| 想看更"活"的群体 | 提高 `W_ALI` 会更快形成秩序，但也会更死板 |

> 经验法则：`SEPARATION_R` 要明显小于 `PERCEPTION`，且 `W_SEP > W_COH`。

## 性能说明

邻居查询目前是 O(N²) 的全量距离矩阵。实测（单核，Python 3.12 + numpy 2.3）：

| 规模 | 纯物理每帧 | 端到端（含绘制） |
| --- | --- | --- |
| 200 只 | 3.1 ms | 17 ms（≈59 FPS） |
| 1000 只 | 101 ms | — |

1000 只时 O(N²) 的代价已经压不住实时性了。要跑到几千只，建议换成**空间网格分桶**
（bin-lattice，Reynolds 原文就提出了）或 KD-tree，把邻居查询降到 O(N·k)；
再往上就该考虑用 NumPy 分块 / CuPy 放到 GPU 上。

## 可以继续玩的方向

- [ ] 鼠标跟随：让鸟群追一个目标点
- [ ] 捕食者：加入威胁源，观察群体被冲散又重组
- [ ] 障碍物绕行：预测碰撞点并提前转向
- [ ] 3D 版本（`pos` / `vel` 换成三维即可，渲染用 `Axes3D`）
- [ ] 网格分桶加速，支持几千只
- [ ] 视野扇形（身后是盲区）、分级群体（sub-flock）

## 参考

- Craig W. Reynolds, *Flocks, Herds, and Schools: A Distributed Behavioral Model*, SIGGRAPH '87 — <https://www.red3d.com/cwr/boids/>
- Craig W. Reynolds, *Steering Behaviors for Autonomous Characters*, GDC 1999
- Tamás Vicsek et al., *Novel Type of Phase Transition in a System of Self-Driven Particles*, 1995
- Felipe Cucker & Steve Smale, *Emergent Behavior in Flocks*, 2007

## License

MIT —— 可自由使用、修改、分发。
