# -*- coding: utf-8 -*-
import h5py
import pandas as pd
import numpy as np

# ==================================================
# 1. 基础设置与文件打开
# ==================================================
sr3_file = r"E:\pycontrol\mxdrm001.sr3"
f = h5py.File(sr3_file, "r")


def get_strings(dataset):
    """提取 HDF5 字节字符串的通用函数"""
    res = []
    for row in dataset:
        val = row[0] if isinstance(row, (np.void, tuple)) else row
        if isinstance(val, bytes):
            res.append(val.decode('utf-8', errors='ignore').strip())
        else:
            res.append(str(val))
    return res


def get_well_names(well_table_dataset):
    """从结构化 WellTable 中提取井名（Name 字段）"""
    names = []
    for row in well_table_dataset:
        # WellTable 是结构化数组，字段: Timestep, Number, Name, Parent, Fraction
        # row 是 np.void，用字段名或索引访问
        if isinstance(row, np.void):
            name_val = row["Name"] if "Name" in row.dtype.names else row[2]
        elif isinstance(row, (tuple, list)):
            name_val = row[2]  # Name 是第3个字段(索引2)
        else:
            name_val = row
        if isinstance(name_val, bytes):
            names.append(name_val.decode('utf-8', errors='ignore').strip())
        else:
            names.append(str(name_val).strip())
    return names


print("正在解析 TimeSeries/WELLS 数据结构...\n")

# ==================================================
# 2. 读取基础映射表
# ==================================================
wells_group = f["TimeSeries/WELLS"]

# 提取全局时间表(真实天数)
times_raw = f["General/MasterTimeTable"][:]
time_days = [float(t[0] if isinstance(t, (tuple, list, np.void, np.ndarray)) else t) for t in times_raw]

# 提取井的映射关系（WellTable 是结构化数组，用专用函数提取 Name 字段）
well_table = get_well_names(wells_group["WellTable"][:])
variables = get_strings(wells_group["Variables"][:])
data = wells_group["Data"][:]

print(f"全局总时间步数: {len(time_days)}")
print(f"模型中定义的井数: {len(well_table)}")
print(f"保存的动态变量数: {len(variables)}")
print(f"底层数据矩阵形状: {data.shape}")

# ==================================================
# 3. 智能解析数据矩阵并构建 DataFrame
# ==================================================
records = []

if len(data.shape) == 3:
    # 动态识别维度 (10, 18, 3) 还是 (10, 3, 18)
    d0, d1, d2 = data.shape
    num_times_in_data = d0

    # 自动判断哪个维度代表"井"，哪个代表"变量"
    # 优先用 well_table 和 variables 的长度同时匹配
    if d1 == len(well_table) and d2 == len(variables):
        dim_wells = 1
        dim_vars = 2
    elif d1 == len(variables) and d2 == len(well_table):
        dim_wells = 2
        dim_vars = 1
    elif d1 == len(well_table):
        dim_wells = 1
        dim_vars = 2
    elif d2 == len(well_table):
        dim_wells = 2
        dim_vars = 1
    else:
        # 兜底：用变量数匹配
        if d1 == len(variables):
            dim_vars = 1
            dim_wells = 2
        elif d2 == len(variables):
            dim_vars = 2
            dim_wells = 1
        else:
            raise ValueError(
                "Dimension mismatch: data.shape=" + str(data.shape)
                + ", wells=" + str(len(well_table))
                + ", vars=" + str(len(variables))
            )

    print(
        f"\n[OK] 侦测到三维张量: {num_times_in_data}个保存时刻, {data.shape[dim_vars]}个变量, {data.shape[dim_wells]}口井。正在安全展开...")

    # 核心修复：获取井数据专属的时间步映射，对齐真实的模拟天数
    try:
        well_t_indices = wells_group["Timesteps"][:]
        # CMG底层索引从1开始，减1对应Python的0索引
        mapped_time_days = [time_days[int(idx) - 1] for idx in well_t_indices]
    except Exception as e:
        print("警告: 无法读取专属 Timesteps，将使用默认顺序天数", e)
        mapped_time_days = time_days[:num_times_in_data]

    # 三重循环拆解张量
    for t in range(num_times_in_data):
        current_day = mapped_time_days[t]

        for v_idx in range(data.shape[dim_vars]):
            for w_idx in range(data.shape[dim_wells]):

                # 根据刚才识别的维度安全取值
                if dim_wells == 2:
                    val = data[t, v_idx, w_idx]
                else:
                    val = data[t, w_idx, v_idx]

                records.append({
                    "TimeStep": t,
                    "Time_Days": current_day,
                    "WellName": well_table[w_idx],
                    "Variable": variables[v_idx],
                    "Value": float(val)
                })

# ==================================================
# 4. 数据透视与保存宽表
# ==================================================
print("\n正在生成结构化宽表...")

df_long = pd.DataFrame(records)

# 将一维长条数据透视为直观的 Excel 表格结构
df_wide = df_long.pivot_table(
    index=["TimeStep", "Time_Days", "WellName"],
    columns="Variable",
    values="Value",
    aggfunc='first'  # 防止重复索引引发异常
).reset_index()

available_columns = df_wide.columns.tolist()
print("\n[SUCCESS] 提取成功！所有可用的动态变量列如下:")
for col in available_columns[3:]:  # 跳过基础索引列
    print(f" - {col}")

csv_file = "All_Wells_Dynamic_Data.csv"
df_wide.to_csv(csv_file, index=False, encoding="utf-8-sig")

print(f"\n全部井数据已成功保存至: {csv_file}")