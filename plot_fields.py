# -*- coding: utf-8 -*-
"""
CMG SR3 动态场图生成脚本
从 SR3 文件中提取网格属性，按时间和 K 层生成 2D 场图（热力图）
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.ticker as ticker
import os

# ==================================================
# 1. 参数配置 - 可按需修改
# ==================================================
SR3_FILE = r"E:\pycontrol\mxdrm001.sr3"
OUTPUT_DIR = "Field_Plots"

# 要绘制的属性列表（键名 → 显示标签）
PROPERTIES = {
    "POR":     (r"Porosity",            "viridis"),
    "PERMI":   (r"PERMI (md)",          "YlOrBr"),
    "PERMJ":   (r"PERMJ (md)",          "YlOrBr"),
    "PERMK":   (r"PERMK (md)",          "YlOrBr"),
    "PRES":    (r"Pressure (kPa)",      "coolwarm"),
    "SO":      (r"Oil Saturation",      "OrRd"),
    "SW":      (r"Water Saturation",    "Blues"),
    "Polymer": (r"Polymer (mole frac)", "Greens"),
}

# 渗透率转换系数 (m^2 → md)
M2_TO_MD = 1.01325e15

# ==================================================
# 2. 数据读取
# ==================================================
f = h5py.File(SR3_FILE, "r")
sp = f["SpatialProperties"]
steps = sorted([s for s in sp.keys() if s.isdigit()])
print(f"SpatialProperties timesteps: {len(steps)}")

# 读取网格维度
grid = f["SpatialProperties/000000/GRID"]
NX = int(grid["IGNTID"][0])
NY = int(grid["IGNTJD"][0])
NZ = int(grid["IGNTKD"][0])
print(f"Grid: NX={NX}, NY={NY}, NZ={NZ} (total={NX*NY*NZ})")

# 读取活跃网格的全局索引 (IPSTCS) 并计算 IJK
ipstcs = grid["IPSTCS"][:]  # 全局 1-indexed 网格索引
nactive = len(ipstcs)
print(f"Active cells: {nactive}")

# 从全局索引反算 (I, J, K) —— CMG 1-indexed
I = np.zeros(nactive, dtype=int)
J = np.zeros(nactive, dtype=int)
K = np.zeros(nactive, dtype=int)
for idx, g in enumerate(ipstcs):
    g0 = int(g) - 1         # 转 0-indexed
    K[idx] = g0 // (NX * NY) + 1
    J[idx] = (g0 % (NX * NY)) // NX + 1
    I[idx] = g0 % NX + 1

print(f"I range: {I.min()}-{I.max()}, J range: {J.min()}-{J.max()}, K range: {K.min()}-{K.max()}")

# 读取全局时间表
times = f["General/MasterTimeTable"][:]
def get_day(timestep_idx):
    """从 MasterTimeTable 提取模拟天数"""
    row = times[timestep_idx]
    if isinstance(row, (tuple, list, np.void, np.ndarray)):
        return float(row[1])  # 字段1 = 天数
    return float(row)

# 读取静态属性（作为背景参考）
por = sp["000000/POR"][:]
permx = sp["000000/PERMI"][:] * M2_TO_MD
permy = sp["000000/PERMJ"][:] * M2_TO_MD
permz = sp["000000/PERMK"][:] * M2_TO_MD

# 将静态属性也纳入可画列表
STATIC_DATA = {
    "POR":   por,
    "PERMI": permx,
    "PERMJ": permy,
    "PERMK": permz,
}

# ==================================================
# 3. 场图绘制函数
# ==================================================
def build_grid_array(values_1d, fill_nan=True):
    """
    将 783 个活跃网格值映射到完整的 NX×NY 网格（指定 K 层）。
    非活跃网格填充 NaN（显示为白色）。
    返回: {K_layer: 2D array (NY, NX)}
    """
    layers = {}
    for k in range(1, NZ + 1):
        arr = np.full((NY, NX), np.nan)
        mask_k = K == k
        if mask_k.any():
            # 行优先: arr[J-1, I-1] = value
            arr[J[mask_k] - 1, I[mask_k] - 1] = values_1d[mask_k]
        layers[k] = arr
    return layers


def plot_single_property(prop_key, label, cmap, timestep_data, k_layers,
                         day, step_name, output_dir):
    """
    绘制单个属性在所有 K 层的子图
    timestep_data: {step_name: 1D array of length nactive}
    """
    nk = len(k_layers)
    if nk == 0:
        return

    cols = min(3, nk)
    rows = (nk + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if nk == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    # 统一颜色范围（排除静态属性跨时间步的问题）
    all_vals = np.concatenate([timestep_data[s] for s in steps if s in timestep_data])
    vmin, vmax = np.nanpercentile(all_vals, [2, 98])

    for idx, k in enumerate(k_layers):
        ax = axes[idx]
        arr = build_grid_array(timestep_data.get(step_name, np.zeros(nactive)))[k]

        im = ax.imshow(arr, origin='upper', cmap=cmap,
                       aspect='auto', vmin=vmin, vmax=vmax)
        ax.set_title(f"K = {k}")
        ax.set_xlabel("I")
        ax.set_ylabel("J")
        plt.colorbar(im, ax=ax, shrink=0.85)

    # 隐藏多余的子图
    for idx in range(nk, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"{label}  @  Step {step_name}  (Day {day:.0f})",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    fname = f"{prop_key}_step{step_name}_day{day:.0f}.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fname


def plot_all_steps_overview(prop_key, label, cmap, timestep_data,
                            k_layer, output_dir):
    """
    所有时间步的单个 K 层总览 —— 一行多列
    """
    nsteps = len(steps)
    cols = min(5, nsteps)
    rows = (nsteps + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.5*rows))
    if nsteps == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    all_vals = np.concatenate([timestep_data[s] for s in steps if s in timestep_data])
    vmin, vmax = np.nanpercentile(all_vals, [2, 98])

    for idx, step in enumerate(steps):
        ax = axes[idx]
        if step in timestep_data:
            arr = build_grid_array(timestep_data[step])[k_layer]
            im = ax.imshow(arr, origin='upper', cmap=cmap,
                           aspect='auto', vmin=vmin, vmax=vmax)
            day = get_day(int(step))
            ax.set_title(f"Step {step}\nDay {day:.0f}")
        ax.set_xlabel("I")
        ax.set_ylabel("J")

    for idx in range(nsteps, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"{label} — K={k_layer} (all timesteps)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    fname = f"{prop_key}_K{k_layer}_all_steps.png"
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fname


# ==================================================
# 4. 主流程：遍历属性和时间步
# ==================================================
print("\n" + "=" * 60)
print("开始生成场图...")
print("=" * 60)

# 区分静态 vs 动态属性
static_keys = {"POR", "PERMI", "PERMJ", "PERMK"}
dynamic_keys = {"PRES", "SO", "SW", "Polymer"}

# 找出哪些 K 层有活跃网格
active_ks = sorted(set(K))
print(f"活跃 K 层: {active_ks}")

# ---- 4a. 静态属性 (只有一层，一次画完) ----
for prop_key in ["POR", "PERMI", "PERMJ", "PERMK"]:
    if prop_key not in PROPERTIES:
        continue
    label, cmap = PROPERTIES[prop_key]
    print(f"\n  Plotting static: {prop_key} ...")
    dummy_data = {"000000": STATIC_DATA[prop_key]}
    plot_single_property(prop_key, label + " (static)", cmap,
                         dummy_data, active_ks, 0, "000000", OUTPUT_DIR)

# ---- 4b. 动态属性 ----
# 先收集所有时间步的动态数据
dynamic_cache = {key: {} for key in dynamic_keys}
for step in steps:
    cmg_ts = int(step)
    base = f"SpatialProperties/{step}"
    for prop_key in dynamic_keys:
        try:
            if prop_key == "Polymer":
                poly_data = f.get(f"{base}/TRRMOL[1]")
                dynamic_cache[prop_key][step] = (
                    poly_data[:] if poly_data is not None else np.zeros(nactive)
                )
            else:
                dynamic_cache[prop_key][step] = f[f"{base}/{prop_key}"][:]
        except Exception as e:
            print(f"  Warning: {prop_key} @ step {step} — {e}")
            dynamic_cache[prop_key][step] = np.full(nactive, np.nan)

# 画图
for prop_key in dynamic_keys:
    if prop_key not in PROPERTIES or not dynamic_cache[prop_key]:
        continue
    label, cmap = PROPERTIES[prop_key]
    print(f"\n  Plotting dynamic: {prop_key} ...")

    data_dict = dynamic_cache[prop_key]

    # (A) 每个时间步的 K 层总览
    for step in steps:
        if step not in data_dict:
            continue
        day = get_day(int(step))
        fname = plot_single_property(prop_key, label, cmap,
                                     data_dict, active_ks,
                                     day, step, OUTPUT_DIR)
        if step == steps[0] or step == steps[-1]:
            print(f"    -> {fname}")

    # (B) 所有时间步总览（取第一个 K 层）
    first_k = active_ks[0]
    fname = plot_all_steps_overview(prop_key, label, cmap,
                                    data_dict, first_k, OUTPUT_DIR)
    print(f"    -> {fname} (K={first_k} overview)")

# 关闭文件
f.close()

print("\n" + "=" * 60)
print(f"Done! All plots saved to: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)
