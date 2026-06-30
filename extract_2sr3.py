# -*- coding: utf-8 -*-
"""
从 2.sr3 大模型提取井动态数据 + 匹配网格属性
模型: 90×120×7 网格, 42792 活跃单元, 112口井(425个射孔段), 70个时间步

匹配策略: 在第一个异质时间步(000013)用 BLOCKP ≈ PRES 匹配井-网格
输出: BigModel_WellGrid_Data.csv
"""
import h5py
import numpy as np
import pandas as pd

SR3_PATH = '2.sr3'
NX, NY, NZ = 90, 120, 7

print("=" * 60)
print("读取 2.sr3 大模型...")
f = h5py.File(SR3_PATH, 'r')

# ============================================================
# 1. 空间属性元数据
# ============================================================
sp = f['SpatialProperties']
sp_steps = sorted([k for k in sp.keys() if k != 'Statistics'])
print(f"  空间时间步: {len(sp_steps)}")

# IPSTCS -> I,J,K
ipstcs = sp['000000']['GRID']['IPSTCS'][:]
n_active = len(ipstcs)
idx0 = ipstcs - 1
K_arr = idx0 // (NX * NY) + 1
J_arr = (idx0 % (NX * NY)) // NX + 1
I_arr = (idx0 % (NX * NY)) % NX + 1
print(f"  活跃单元: {n_active}")

# 静态属性
static_cache = {}
for prop in ['POROS', 'PERMI', 'PERMJ', 'PERMK']:
    static_cache[prop] = sp['000000'][prop][:]

# 时间表
mtt = f['General/MasterTimeTable'][:]
sp_day_map = {}
for row in mtt:
    sp_day_map[int(row['Index'])] = float(row['Offset in days'])

# ============================================================
# 2. 井数据
# ============================================================
ts = f['TimeSeries/WELLS']
well_vars = [str(v).replace("b'", "").replace("'", "") for v in ts['Variables'][:]]
well_timesteps = ts['Timesteps'][:]  # (70,)
well_data = ts['Data'][:]  # (70, 45, 425)
origins = [str(o).replace("b'", "").replace("'", "") for o in ts['Origins'][:]]
n_t, n_v, n_o = well_data.shape

KEY_VARS = ['BHP', 'BLOCKP', 'OILRATSC', 'WATRATSC', 'GASRATSC', 'LIQRATSC',
            'OILVOLSC', 'WATVOLSC', 'ONFRAC', 'WHP', 'WELLSTATE', 'CGLIFT']
var_idx = {}
for v in KEY_VARS:
    try:
        var_idx[v] = well_vars.index(v)
    except ValueError:
        pass
print(f"\n  井数据: {n_t}时间步 × {n_v}变量 × {n_o}射孔段")

# ============================================================
# 3. 井-网格匹配 (多时间步回退策略)
# ============================================================
print("\n" + "=" * 60)
print("井-网格匹配 (BLOCKP ≈ PRES, 多时间步回退)...")

# 对每个origin，按优先级尝试不同时间步匹配
MATCH_CANDIDATES = [1, 35, 40, 5, 10, 20, 30, 45, 50, 60]  # well time indices

origin_to_cell = {}
match_stats = []
matched_set = set()

for match_ti in MATCH_CANDIDATES:
    spatial_step = int(well_timesteps[match_ti])
    step_str = f"{spatial_step:06d}"
    if step_str not in sp:
        continue
    pres = sp[step_str]['PRES'][:]
    blkp_arr = well_data[match_ti, var_idx['BLOCKP'], :]

    for oi, origin in enumerate(origins):
        if origin in matched_set:
            continue
        blkp = float(blkp_arr[oi])
        if np.isnan(blkp) or blkp <= 0:
            continue
        diff = np.abs(pres - blkp)
        best_idx = np.argmin(diff)
        best_diff = float(diff[best_idx])

        # 仅接受 diff < 1.0 kPa 的匹配
        if best_diff > 1.0:
            continue

        origin_to_cell[origin] = {
            'CellIdx': int(best_idx),
            'I': int(I_arr[best_idx]),
            'J': int(J_arr[best_idx]),
            'K': int(K_arr[best_idx]),
            'PRES_match': float(pres[best_idx]),
            'BLOCKP': blkp,
            'diff': best_diff,
            'match_ti': match_ti
        }
        match_stats.append({
            'Origin': origin, 'diff': best_diff,
            'I': int(I_arr[best_idx]),
            'J': int(J_arr[best_idx]),
            'K': int(K_arr[best_idx]),
            'PRES_cell': float(pres[best_idx]),
            'BLOCKP_well': blkp,
            'match_ti': match_ti
        })
        matched_set.add(origin)

    if len(matched_set) >= 112:
        break

print(f"  匹配策略: 候选时间步={MATCH_CANDIDATES[:4]}...")

df_match = pd.DataFrame(match_stats)
print(f"\n  匹配结果: {len(df_match)}/{n_o} 射孔段匹配成功")
print(f"  BLOCKP-PRES差异: min={df_match['diff'].min():.4f}, max={df_match['diff'].max():.4f}, "
      f"median={df_match['diff'].median():.4f}, mean={df_match['diff'].mean():.4f}")
good = (df_match['diff'] < 0.1).sum()
ok   = (df_match['diff'] < 1.0).sum()
print(f"  完美匹配(diff<0.1): {good}, 可接受(diff<1): {ok}")
print(f"  网格分布: I=[{df_match['I'].min()},{df_match['I'].max()}], "
      f"J=[{df_match['J'].min()},{df_match['J'].max()}], K=[{df_match['K'].min()},{df_match['K'].max()}]")
print(f"  唯一网格单元数: {df_match.groupby(['I','J','K']).ngroups}")

# 按match_ti统计
if 'match_ti' in df_match.columns:
    print(f"  按匹配时间步分布: {df_match['match_ti'].value_counts().sort_index().to_dict()}")

# ============================================================
# 4. 提取匹配网格的时间序列属性
# ============================================================
print("\n" + "=" * 60)
print("提取网格时间序列属性...")

grid_records = []
for origin, cell_info in origin_to_cell.items():
    cell_idx = cell_info['CellIdx']
    static_row = {prop: float(static_cache[prop][cell_idx]) for prop in static_cache}
    for ti in range(n_t):
        spatial_step = int(well_timesteps[ti])
        step_str = f"{spatial_step:06d}"
        row = {'Origin': origin, 'TimeIdx': ti}
        row.update(static_row)
        if step_str in sp:
            for prop in ['PRES', 'SO', 'SW']:
                row[prop] = float(sp[step_str][prop][cell_idx])
        grid_records.append(row)

df_grid = pd.DataFrame(grid_records)
print(f"  网格数据: {df_grid.shape[0]} 行")

# ============================================================
# 5. 井时间序列
# ============================================================
print("重构井时间序列...")
well_records = []
for oi, origin in enumerate(origins):
    if origin not in origin_to_cell:
        continue
    for ti in range(n_t):
        spatial_step = int(well_timesteps[ti])
        row = {'Origin': origin, 'TimeIdx': ti,
               'Time_Days': sp_day_map.get(spatial_step, np.nan)}
        for v, vi in var_idx.items():
            row[v] = float(well_data[ti, vi, oi])
        well_records.append(row)

df_wells = pd.DataFrame(well_records)
print(f"  井数据: {df_wells.shape[0]} 行")

# ============================================================
# 6. 融合
# ============================================================
print("融合...")
df_merged = df_wells.merge(df_grid, on=['Origin', 'TimeIdx'], how='inner')
df_merged = df_merged.merge(
    df_match[['Origin', 'I', 'J', 'K']], on='Origin', how='left'
)
df_merged = df_merged.sort_values(['Origin', 'TimeIdx']).reset_index(drop=True)
print(f"  融合后: {df_merged.shape[0]} 行 × {df_merged.shape[1]} 列")

# ============================================================
# 7. 保存
# ============================================================
output_path = 'BigModel_WellGrid_Data.csv'
df_merged.to_csv(output_path, index=False)
n_origins = df_merged['Origin'].nunique()
n_wells = len(set(o.split('_')[0] for o in df_merged['Origin'].unique()))
print(f"\n数据已保存: {output_path}")
print(f"  {len(df_merged)} 行 × {len(df_merged.columns)} 列")
print(f"  射孔段: {n_origins}, 井: {n_wells}")
print(f"  时间步: {df_merged['TimeIdx'].nunique()}")

print(f"\n=== 数据概览 ===")
for col in ['BHP', 'OILRATSC', 'WATRATSC', 'POROS', 'PERMI', 'PRES', 'SO']:
    if col in df_merged.columns:
        vals = df_merged[col].dropna()
        if len(vals) > 0:
            print(f"  {col}: [{vals.min():.4g}, {vals.max():.4g}], mean={vals.mean():.4g}")

f.close()
print("\n完成!")
