# -*- coding: utf-8 -*-

import h5py
import pandas as pd
import numpy as np

# ==================================================
# 1. SR3文件路径
# ==================================================
sr3_file = r"E:\pycontrol\mxdrm001.sr3"

# ==================================================
# 2. 打开SR3并获取时间步
# ==================================================
f = h5py.File(sr3_file, "r")

steps = sorted(
    [s for s in f["SpatialProperties"].keys()
     if s.isdigit()]
)

print(f"网格动态场时间步数: {len(steps)}")
print(f"起始时间步: {steps[0]}")
print(f"结束时间步: {steps[-1]}")

# ==================================================
# 3. 先获取静态属性，拿到总网格数 ncell
# ==================================================
grid = f["SpatialProperties/000000/GRID"]

poro = f["SpatialProperties/000000/POR"][:]
permx = f["SpatialProperties/000000/PERMI"][:]
permy = f["SpatialProperties/000000/PERMJ"][:]
permz = f["SpatialProperties/000000/PERMK"][:]

ncell = len(poro)
print(f"\n模型总网格数: {ncell}")

# ==================================================
# 4. 尝试读取I J K 并进行长度校验
# ==================================================
try:
    I_raw = grid["IGNTID"][:]
    J_raw = grid["IGNTJD"][:]
    K_raw = grid["IGNTKD"][:]

    # 情况1: IJK 是标量 → 代表网格维度 NX, NY, NZ
    if I_raw.shape == (1,):
        NX, NY, NZ = int(I_raw[0]), int(J_raw[0]), int(K_raw[0])
        total_cells = NX * NY * NZ
        print(f"检测到网格维度: NX={NX}, NY={NY}, NZ={NZ} (总网格={total_cells})")
        print(f"活跃网格数: {ncell} (POR 数组长度)")

        if total_cells == ncell:
            # 全部活跃，直接按行优先计算 IJK
            print("全部网格活跃，按行优先顺序计算 IJK 坐标")
            I = np.zeros(ncell, dtype=int)
            J = np.zeros(ncell, dtype=int)
            K = np.zeros(ncell, dtype=int)
            for idx in range(ncell):
                K[idx] = idx // (NX * NY) + 1
                J[idx] = (idx % (NX * NY)) // NX + 1
                I[idx] = idx % NX + 1
        else:
            # 有非活跃网格：用 IPSTCS 数组获取每个活跃网格的全局索引
            print(f"注意: {total_cells - ncell} 个非活跃网格, 从 IPSTCS 获取活跃网格坐标...")
            if "IPSTCS" in grid and len(grid["IPSTCS"][:]) == ncell:
                ipstcs = grid["IPSTCS"][:]  # 全局 1-indexed 网格索引
                I = np.zeros(ncell, dtype=int)
                J = np.zeros(ncell, dtype=int)
                K = np.zeros(ncell, dtype=int)
                for idx, g in enumerate(ipstcs):
                    g0 = int(g) - 1
                    K[idx] = g0 // (NX * NY) + 1
                    J[idx] = (g0 % (NX * NY)) // NX + 1
                    I[idx] = g0 % NX + 1
                print(f"成功重建 IJK 坐标: I=[{I.min()},{I.max()}], J=[{J.min()},{J.max()}], K=[{K.min()},{K.max()}]")
            else:
                print("警告: 未找到 IPSTCS，使用一维默认编号")
                I = np.arange(ncell)
                J = np.zeros(ncell, dtype=int)
                K = np.zeros(ncell, dtype=int)

    # 情况2: IJK 是数组 → 直接使用（需长度校验）
    elif len(I_raw) == ncell:
        I = I_raw.astype(int)
        J = J_raw.astype(int)
        K = K_raw.astype(int)
        print("成功读取完整的 IJK 坐标数组")

    else:
        print(f"警告: IJK 数组长度({len(I_raw)})与活跃网格数({ncell})不符，使用一维默认编号")
        I = np.arange(ncell)
        J = np.zeros(ncell, dtype=int)
        K = np.zeros(ncell, dtype=int)

except Exception as e:
    print(f"\n未找到 IJK 数组信息 ({e})，使用一维默认编号")
    I = np.arange(ncell)
    J = np.zeros(ncell, dtype=int)
    K = np.zeros(ncell, dtype=int)

# ==================================================
# 5. 时间表解析
# ==================================================
try:
    times = f["General/MasterTimeTable"][:]
    print("读取全局时间表成功")
except:
    times = np.arange(len(steps))
    print("使用时间步序号")

# ==================================================
# 6. 构建动静态场数据集
# ==================================================
records = []

# 定义渗透率转换系数 (从 m^2 转换回 md)
M2_TO_MD = 1.01325e15

print("\n开始提取网格数据...")
for t_index, step in enumerate(steps):
    # step 名称即为 CMG 时间步号（如 '000008' → 实际时间步 8）
    cmg_timestep = int(step)

    # --------------------------------------------
    # 当前时间 (安全提取)
    # --------------------------------------------
    try:
        # MasterTimeTable 每行: (timestep_index, days, date)
        # 用 CMG 时间步号直接索引，取第 2 个字段（模拟天数）
        if cmg_timestep < len(times):
            row = times[cmg_timestep]
            if isinstance(row, (tuple, list, np.void, np.ndarray)):
                current_time = row[1]   # 字段1 = 实际模拟天数
            else:
                current_time = row
        else:
            current_time = cmg_timestep  # 超出范围时用步号兜底

        # 针对HDF5中可能存在的字节字符串 (bytes) 进行解码处理
        if isinstance(current_time, bytes):
            current_time = current_time.decode('utf-8')
    except:
        current_time = cmg_timestep

    # --------------------------------------------
    # 动态变量提取
    # --------------------------------------------
    try:
        pres = f[f"SpatialProperties/{step}/PRES"][:]
        so = f[f"SpatialProperties/{step}/SO"][:]
        sw = f[f"SpatialProperties/{step}/SW"][:]

        # 注意：这里读取了组分1（通常是聚合物），如果报错，说明你的模型里没有这个组分
        # 可以用 get() 方法安全读取，避免键不存在时报错
        poly_data = f.get(f"SpatialProperties/{step}/TRRMOL[1]")
        poly = poly_data[:] if poly_data is not None else np.zeros(ncell)

    except Exception as e:
        print(f"读取时间步 {step} 动态场时出错: {e}")
        continue

    # --------------------------------------------
    # 拼装所有网格数据
    # --------------------------------------------
    for cell in range(ncell):
        records.append({
            "CellID": cell,
            "I": int(I[cell]),
            "J": int(J[cell]),
            "K": int(K[cell]),
            "TimeStep": t_index,
            "Time_Days": float(current_time),

            # 静态属性
            "POROS": float(poro[cell]),
            "PERMI_md": float(permx[cell]) * M2_TO_MD,  # 转换为 md
            "PERMJ_md": float(permy[cell]) * M2_TO_MD,
            "PERMK_md": float(permz[cell]) * M2_TO_MD,

            # 动态场
            "PRES": float(pres[cell]),
            "SO": float(so[cell]),
            "SW": float(sw[cell]),
            "Polymer": float(poly[cell])
        })

# ==================================================
# 7. 数据合并与保存
# ==================================================
df = pd.DataFrame(records)

print("\n数据提取完成！")
print(f"数据集形状: {df.shape}")
print("\n数据前5行预览:")
print(df.head())

# 保存为 CSV
csv_file = "Grid_Spatial_Data.csv"
df.to_csv(csv_file, index=False, encoding="utf-8-sig")
print(f"\n静态+动态场网格数据已保存至: {csv_file}")

# ==================================================
# 关闭文件
# ==================================================
f.close()