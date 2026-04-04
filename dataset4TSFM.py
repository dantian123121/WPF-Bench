import os
import h5py
import torch
import pandas as pd
import xarray as xr
import numpy as np
from torch.utils.data import Dataset
import random
from datetime import timedelta
from pathlib import Path
from utils.timefeatures import time_features
import math

import config

class WindPowerDataset(Dataset):
    """
    Dataset for wind power forecasting.
    Handles multi-region data loading and a two-stage splitting process.
    """
    def __init__(self, mode, history_len, pred_len,label_len, climate_features, data_split,
                 station_holdout_split, future_climate_strategy,
                 future_climate_source='ERA5',
                 nwp_data_path=None,
                 nwp_forecast_interval_hours=3,
                 nwp_forecasts_to_use=1,
                 station_split_seed=42,
                 scalers=None, normalization='standardization',cli_choose='bilinear',
                 embed='timeF', freq='h',percent=1.0, forecasting_model='TimeCMA',
                 use_time_mask=0,args=None, data_regions= None):
        self.all_power = None
        self.all_stations = None
        self.all_era5 = None
        self.all_nwp = None
        self.args=args
        self.cli_choose=cli_choose
        self.mode = mode
        self.history_len = history_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.climate_features = climate_features
        self.future_climate_strategy = future_climate_strategy
        self.future_climate_source = future_climate_source
        self.nwp_forecasts_to_use = nwp_forecasts_to_use
        self.normalization = normalization
        self.use_time_mask = use_time_mask
        self.timeenc = 0 if embed != 'timeF' else 1
        self.freq = freq
        self.percent = percent
        self.forecasting_model = forecasting_model

        if self.mode != 'train':
            self.scalers = scalers
        self.max_nwp_points = 0
        if self.future_climate_source == 'NWP':
            self.max_nwp_points = math.ceil(self.pred_len / nwp_forecast_interval_hours)
        else:
            self.max_nwp_points=self.pred_len

        # self._load_power_and_era5_data(config.data_regions)
        # if self.future_climate_source == 'NWP':
        #     self.nwp_ds = None
        #     self._load_nwp_data(nwp_data_path)

        if args.ZS_data_regions is not None and mode == 'test_station':
            regions = args.ZS_data_regions
            station_holdout_split=1
        else:
            regions = args.data_regions
        for region in regions:
            self._load_power_and_era5_data([region])
            if  self.all_era5 is not None:
                self.all_era5.update(self.station_climate_data)
            else:
                self.all_era5 = self.station_climate_data

            if self.future_climate_source == 'NWP':
                #self.nwp_ds = None
                nwp_data_path = config.data_root / "NWP"/ region
                self._load_nwp_data(nwp_data_path)
                if hasattr(self, 'station_nwp_data'):
                    if self.all_nwp is not None:
                        self.all_nwp.update(self.station_nwp_data)
                    else:
                        self.all_nwp = self.station_nwp_data
                del self.station_nwp_data
            del self.stations_df_master
            del self.station_climate_data

        self._split_stations(station_holdout_split, station_split_seed)
        self.power_df_split={}
        self._select_data_by_mode(mode, data_split)


        # self.station_climate_data,self.station_nwp_data=self.normalize_data()
        self.all_era5,self.all_nwp=self.normalize_data()

        self.samples = self._create_samples_index()

    def add_time_features(self, time_index, timeenc, freq):
        """
        根据 time_index 生成时间特征数组。
        这个方法不再负责拼接，只负责生成。
        """
        if timeenc == 0:
            # --- 【关键修复】生成全部 6 个特征，并且不进行归一化 ---
            # gen_prompt_emb.py 需要的是原始的整数值
            time_features_arr = np.stack([
                time_index.year,
                time_index.month,
                time_index.day,
                time_index.weekday,
                time_index.hour,
                time_index.minute
            ], axis=1)  # 直接生成 (L, 6) 的形状
        elif timeenc == 1:
            # 保持原来的逻辑，调用 time_features 函数
            time_features_arr = time_features(time_index, freq=freq)  # 假设返回 (N, L)
            time_features_arr = time_features_arr.transpose(1, 0)  # 转置为 (L, N)

        return time_features_arr


    def interpolate_sparse_invalid(self,series):
        """
        对序列进行条件插值：
        - 连续 1~2 个 invalid_values：线性插值
        - 连续 >2 个 invalid_values：全部设为 0
        """
        # 创建副本，避免修改原数据
        s = series.copy()
        mask = s.isna() | (s == 0)  # 标记 0 和 NaN 为无效
        interpolated = s.copy()  # 结果序列

        # 找出所有连续的无效值块
        if mask.any():
            # 使用 cumsum 拆分连续段
            group_ids = (~mask).cumsum()[mask]  # 只看无效位置的分组
            invalid_groups = mask.groupby(group_ids).apply(lambda x: x.index.tolist())

            for _, idx_list in invalid_groups.items():
                length = len(idx_list)
                if length > 2:
                    # 连续超过2个：全部设为 0
                    interpolated.loc[idx_list] = 0.0
                else:
                    # 长度 <=2：尝试线性插值（基于前后非无效值）
                    # 临时设为 NaN，然后整体线性插值（只影响小段）
                    interpolated.loc[idx_list] = np.nan

            # 对标记为 NaN 的部分（即 ≤2 的段）进行线性插值（仅限前后有数据）
            interpolated = interpolated.interpolate(method='linear', limit_direction='both', inplace=False)

            interpolated = interpolated.fillna(0.0)

        return interpolated

    def _load_power_and_era5_data(self, regions):
        all_power_dfs, all_station_dfs = [], []
        power_data_root = config.data_root / "wind_power"
        region_str = "_".join(regions)
        if (power_data_root/f"{region_str}_power.csv").exists() and (power_data_root/f"{region_str}_station.csv").exists():
            self.power_df_master=pd.read_csv(power_data_root/f"{region_str}_power.csv",index_col=0, parse_dates=True)
            # self.power_df_master.columns = self.power_df_master.columns.astype(int)
            self.stations_df_master=pd.read_csv(power_data_root/f"{region_str}_station.csv")
        else:
            for region in regions:
                power_csv, station_csv = power_data_root / region / 'power.csv', power_data_root / region / 'number_lon_lat_cap.csv'
                if power_csv.exists() and station_csv.exists():
                    all_power_dfs.append(pd.read_csv(power_csv, index_col=0, parse_dates=True))
                    all_station_dfs.append(pd.read_csv(station_csv))
            self.power_df_master = pd.concat(all_power_dfs, axis=1)

            # 定义起止时间
            hist_start_time = self.power_df_master.index.min()
            hist_end_time = self.power_df_master.index.max()

            # 生成该时间段内的完整小时时间序列
            full_index = pd.date_range(start=hist_start_time, end=hist_end_time, freq='H')

            # 获取当前 df 在这个范围内的已有索引
            existing_in_range = self.power_df_master.index[
                (self.power_df_master.index >= hist_start_time) &
                (self.power_df_master.index <= hist_end_time)
                ]

            # 找出缺失的时间点
            missing_index = full_index.difference(existing_in_range)

            # 如果有缺失的时间，则创建一个全0的数据框来补充
            if len(missing_index) > 0:
                # 创建一个以 missing_index 为索引，列与原 df 相同，值全为 0 的 DataFrame
                cols = self.power_df_master.columns
                df_to_add = pd.DataFrame(0.0, index=missing_index, columns=cols)

                # 使用 pd.concat 拼接原数据和补全数据，并重新排序索引
                self.power_df_master = pd.concat([self.power_df_master, df_to_add]).sort_index()

                print(f"已补充 {len(missing_index)} 行缺失数据，时间范围：{hist_start_time} 到 {hist_end_time}")
            else:
                print("指定时间范围内无缺失时间点，无需补充。")

            # self.power_df_master.columns = self.power_df_master.columns.astype(int)
            self.stations_df_master = pd.concat(all_station_dfs, axis=0).drop_duplicates(subset='number').reset_index(drop=True)
            self.power_df_master = self.power_df_master.apply(self.interpolate_sparse_invalid, axis=0)
            self.power_df_master.to_csv(power_data_root/f"{region_str}_power.csv")
            self.stations_df_master.to_csv(power_data_root/f"{region_str}_station.csv", index=False)
        self.stations_df_master['number'] = self.stations_df_master['number'].astype(str)
        if  self.all_power is not None:
            new_power_dict = {
                col: self.power_df_master[col].fillna(0)
                for col in self.power_df_master.columns
            }
            self.all_power.update(new_power_dict)  # 添加/更新键值对
            self.all_stations = pd.concat(
                [self.all_stations, self.stations_df_master],
                ignore_index=True  # 可选：重置索引为 0,1,2,...
            )
        else:
            self.all_power = {
                col: self.power_df_master[col].fillna(0)
                for col in self.power_df_master.columns
            }
            self.all_stations=self.stations_df_master
        # save_dir = config.climate_data_dir / "era5_station"
        del self.power_df_master

        climate_data_dir=config.climate_data_dir /f'{region_str}'
        save_dir = climate_data_dir / "era5_station"
        # 检查目录是否存在且是目录
        if save_dir.exists() and save_dir.is_dir():
            print(f"📁 发现气候数据目录：{save_dir}，正在加载...")

            self.station_climate_data = {}

            # 找到所有 .csv 文件
            csv_files = list(save_dir.glob("*.csv"))
            #print(f"📊 共找到 {len(csv_files)} 个站点数据文件。")

            for file_path in csv_files:
                try:
                    station_id_str = file_path.stem  # 去掉 .csv 后缀
                    station_id = str(station_id_str)  # 转为整数 ID

                    # 读取 CSV
                    df = pd.read_csv(file_path)

                    # 确保 'valid_time' 列存在并转为 datetime
                    if 'valid_time' not in df.columns:
                        print(f"❌ 跳过 {file_path}：缺少 'valid_time' 列")
                        continue

                    df['valid_time'] = pd.to_datetime(df['valid_time'])
                    df.set_index('valid_time', inplace=True)  # 设置索引

                    # 存入字典
                    self.station_climate_data[station_id] = df
                    #print(f"✅ 已加载站点 {station_id}")

                except Exception as e:
                    print(f"⚠️ 加载 {file_path} 失败: {e}")

            print(f"完成！共加载 {len(self.station_climate_data)} 个站点数据。")
            return

        cache_path = climate_data_dir / "era5_cached.csv"
        if cache_path.exists():
            print("Loading ERA5 data from cache...")
            df = pd.read_csv(cache_path, parse_dates=['valid_time'])
            self.climate_ds = df.set_index(['valid_time', 'latitude', 'longitude']).to_xarray()
        else:
            print("Creating ERA5 data cache...")
            nc_files = [p for p in climate_data_dir.rglob('*.nc') if p.is_file()]
            if not nc_files:
                print(f"Warning: No .nc files found in {climate_data_dir}. ERA5 data not loaded.")
                self.climate_ds = None
                return
            self.climate_ds = xr.open_mfdataset(sorted(nc_files), combine='by_coords', compat='no_conflicts')
            if 'ssrd' in self.climate_ds:
                # 执行转换
                self.climate_ds['ssrd'] = self.climate_ds['ssrd'] / 3600.0

                # （可选）更新变量的属性，使其更清晰
                self.climate_ds['ssrd'].attrs['units'] = 'W m**-2'
                self.climate_ds['ssrd'].attrs['long_name'] = 'Surface solar radiation downwards (hourly average)'
                self.climate_ds['ssrd'].attrs['standard_name'] = 'surface_downwelling_shortwave_flux_in_air_hourly_mean'

                print("已将 'ssrd' 从 J/m² 转换为 W/m² (小时平均功率)")
            else:
                print("警告: 数据集中未找到 'ssrd' 变量。可用变量有:", list(self.climate_ds.data_vars))
            self.climate_ds.to_dataframe().reset_index().to_csv(cache_path, index=False)
        self.station_climate_data = {}  # dict: station_id -> pd.DataFrame(time x climate_features)

        for _, row in self.stations_df_master.iterrows():
            station_id = str(row['number'])
            lat, lon = row['lat'], row['lon']

            if self.cli_choose == 'bilinear':
                interp_data = self.climate_ds.interp(longitude=lon, latitude=lat, method='linear')
            elif self.cli_choose == 'nearest':
                interp_data = self.climate_ds.sel(longitude=lon, latitude=lat, method='nearest')
            else:
                raise ValueError(f"Unsupported cli_choose: {self.cli_choose}")

            # 提取该站点所有时间的气候数据
            df_cli = interp_data[['u100', 'v100', 't2m', 'd2m', 'sp', 'ssrd']].to_dataframe().reset_index()
            df_cli = df_cli.set_index('valid_time')[['u100', 'v100', 't2m', 'd2m', 'sp', 'ssrd']].sort_index()

            # 存入字典
            self.station_climate_data[station_id] = df_cli

        self.climate_ds.close()
        del self.climate_ds  # 释放内存
        # 确保目标目录存在

        save_dir.mkdir(parents=True, exist_ok=True)

        # 遍历每个站点并保存为 CSV
        for station_id, df in self.station_climate_data.items():
            if not isinstance(df, pd.DataFrame):
                print(f"跳过非 DataFrame 数据: 站点 {station_id}")
                continue
            # 构造文件路径
            file_path = save_dir / f"{station_id}.csv"
            # 保存为 CSV，不保存索引名（如 valid_time 作为列）
            df_reset = df.reset_index()  # 把 valid_time 从索引变成列
            df_reset.to_csv(file_path, index=False)
            print(f"✅ 已保存站点 {station_id} 到 {file_path}")

    def _load_nwp_data(self, nwp_data_path):
        if not nwp_data_path:
            print("Warning: `future_climate_source` is 'NWP' but `nwp_data_path` is not provided.")
            return

        nwp_root = Path(nwp_data_path)

        # 假设 self.nwp_root 和 self.pred_len 是已定义的属性
        nwp_save_dir = nwp_root/f"nwp_station_pred{self.pred_len}_{self.nwp_forecasts_to_use}"
        # 初始化存储站点数据的字典
        self.station_nwp_data = {}

        # 检查目录是否存在
        if nwp_save_dir.exists() and nwp_save_dir.is_dir():
            #print(f"正在从 {nwp_save_dir} 读取站点NWP数据...")

            # 遍历目录下所有 .csv 文件
            for file_name in  list(nwp_save_dir.glob("*.csv")):
                if file_name.exists():
                    station_id_str = file_name.stem  # 去掉 .csv 后缀
                    station_id= str(station_id_str)

                    # 读取 CSV
                    df = pd.read_csv(file_name)

                    # 确保关键列存在
                    # if 'forecast_time' not in df.columns or 'step' not in df.columns:
                    #     print(f"警告：文件 {file_name} 缺少 'forecast_time' 或 'step' 列，跳过...")
                    #     continue

                    # 转换 forecast_time 为 datetime
                    df['forecast_time'] = pd.to_datetime(df['forecast_time'])

                    # 转换 step 为 timedelta（原始是类似 '0 days 03:00:00' 的字符串）
                    df['step'] = pd.to_timedelta(df['step'])

                    # 设置 MultiIndex
                    df.set_index(['forecast_time', 'step'], inplace=True)

                    # 存入字典
                    self.station_nwp_data[station_id] = df

                    #print(f"已加载站点 {station_id} 的数据: {df.shape}")

            print(f"共加载 {len(self.station_nwp_data)} 个站点的NWP数据。")
            return

        cache_path = nwp_root / f"nwp_cache_pred{self.pred_len}_{self.nwp_forecasts_to_use}.csv"

        if cache_path.exists():
            print(f"Loading NWP data from cache: {cache_path}")
            df = pd.read_csv(cache_path, parse_dates=['forecast_time', 'valid_time'])
            df['step'] = pd.to_timedelta(df['step'])
            self.nwp_ds = df.set_index(['forecast_time', 'step', 'latitude', 'longitude']).to_xarray()
        else:

            print(f"Creating NWP data cache at {nwp_root}...")
            try:
                # Define the paths to the new CSV files
                pres_rad_path = nwp_root / "merged_Pres_Rad.csv"
                t_dt_path = nwp_root / "merged_T_DT.csv"
                wind_uv_path = nwp_root / "merged_wind_UV.csv"

                def read_csv_fast(csv_path, date_cols=['ref_date_time', 'valid_date_time']):
                    # Step 1: 先将指定列为字符串类型读入（避免自动解析）
                    df = pd.read_csv(
                        csv_path,
                        dtype={col: "string" for col in date_cols},  # 明确作为字符串读取
                        # 如果还有其他列想指定类型也可以加
                    )
                    # Filter data to include only forecast hours up to self.pred_len
                    df = df[df['forecast_hour'] <= self.pred_len+3+(self.nwp_forecasts_to_use-1)*6]
                    # Step 2: 批量去除 b'...' 标记（向量化操作！快）
                    for col in date_cols:
                        extracted = df[col].str.extract(r'(\d{10})', expand=False)  # 匹配10位数字
                        df[col] = pd.to_datetime(extracted, format='%Y%m%d%H', errors='coerce')

                    # Step 3: 使用 pd.to_datetime 批量解析（向量化！极快）
                    for col in date_cols:
                        df[col] = pd.to_datetime(df[col], format='%Y%m%d%H')

                    return df

                df_pres_rad = read_csv_fast(pres_rad_path)
                df_t_dt = read_csv_fast(t_dt_path)
                df_wind_uv = read_csv_fast(wind_uv_path)

                # Merge the dataframes on common identifier columns
                merge_cols = ['ref_date_time', 'valid_date_time', 'forecast_hour', 'lat', 'lon']
                merged_df = pd.merge(df_pres_rad, df_t_dt, on=merge_cols, how='inner')
                merged_df = pd.merge(merged_df, df_wind_uv, on=merge_cols, how='inner')



                # Rename columns to match xarray's expected coordinate names
                merged_df = merged_df.rename(columns={
                    'ref_date_time': 'forecast_time',
                    'lat': 'latitude',
                    'lon': 'longitude'
                })

                # Convert 'forecast_hour' to a timedelta 'step'
                merged_df['step'] = pd.to_timedelta(merged_df['forecast_hour'], unit='h')

                # Drop the original 'forecast_hour' and 'valid_date_time' columns
                # 'valid_time' will be derived from 'forecast_time' + 'step' for consistency
                merged_df = merged_df.drop(columns=['forecast_hour', 'valid_date_time'])

                # Set the multi-index for the xarray Dataset and convert
                merged_df = merged_df.set_index(['forecast_time', 'step', 'latitude', 'longitude'])
                merged_df = merged_df.loc[~merged_df.index.duplicated(keep='first')]
                self.nwp_ds = merged_df.to_xarray()

                def uniformize_radiation_to_3h_mean(ds, rad_var='rad_downward_Wm2'):
                    """
                    将 ds[rad_var] 中 step 为 6 的倍数的数据，从 6小时均值 转换为 最近3小时均值
                    使用公式：recent_3h = 2 * 6h_avg - prev_3h
                    """
                    # 提取变量
                    rad = ds[rad_var].copy()  # 不修改原数据

                    # 获取 step 坐标
                    steps = ds['step']

                    # === 关键修复：判断 step 是否是 timedelta 类型 ===
                    if steps.dtype == 'timedelta64[ns]':
                        # 转为小时数（float），然后转 int
                        steps_hours = steps.dt.total_seconds() / 3600
                        steps_hours = steps_hours.astype(int)  # 转为整数小时
                    elif steps.dtype == 'datetime64[ns]':
                        raise ValueError("step should not be datetime! Check your data.")
                    else:
                        # 假设已经是数值类型（int/float）
                        steps_hours = steps.astype(int)

                    # 找出所有 step 是 6 的倍数的索引
                    step_is_6x = (steps_hours % 6 == 0) & (steps_hours >= 6)  # 排除 step=0（如果存在）
                    target_steps = steps.where(step_is_6x, drop=True)

                    if len(target_steps) == 0:
                        print("No step is multiple of 6, skip.")
                        return ds

                    for s in target_steps.values:
                        # s 是 timedelta64 类型，例如 6h, 12h, ...
                        s_hours = int(s / np.timedelta64(1, 'h'))  # 转为整数小时

                        if s_hours < 6:
                            continue

                        prev_s_hours = s_hours - 3
                        prev_s = np.timedelta64(prev_s_hours, 'h')
                        if prev_s not in steps:
                            continue  # 跳过无法匹配的情况

                        # 构建条件：所有其他维度相同，只换 step
                        current_sel = {'step': s}
                        prev_sel = {'step': prev_s}

                        # 获取当前（6小时均值）和前一个（3小时均值）
                        rad_6h = rad.sel(**current_sel)
                        rad_prev_3h = rad.sel(**prev_sel)

                        # 计算最近3小时估计值
                        rad_recent_3h = 2 * rad_6h - rad_prev_3h

                        # 替换原值
                        rad.loc[current_sel] = rad_recent_3h

                    # 更新 Dataset
                    ds_updated = ds.copy()
                    ds_updated[rad_var] = rad
                    return ds_updated

                self.nwp_ds = uniformize_radiation_to_3h_mean(self.nwp_ds, rad_var='rad_downward_Wm2')

                # Assign 'valid_time' as a coordinate, derived from 'forecast_time' and 'step'
                self.nwp_ds = self.nwp_ds.assign_coords(valid_time=self.nwp_ds.forecast_time + self.nwp_ds.step)

                name_mapping = {
                    'U_100m_ms': 'u100',
                    'V_100m_ms': 'v100',
                    'TMP_2m_K': 't2m',
                    'DPT_2m_K': 'd2m',
                    'pres_ground_Pa': 'sp',
                    'rad_downward_Wm2': 'ssrd'
                }

                self.nwp_ds = self.nwp_ds.rename(name_mapping)
                # Cache the processed data
                self.nwp_ds.to_dataframe().reset_index().to_csv(cache_path, index=False, date_format='%Y-%m-%d %H:%M:%S')
                print("NWP cache created successfully.")

            except (FileNotFoundError, OSError) as e:
                print(f"Warning: Could not load NWP data. Path {nwp_root} might be incorrect or empty. {e}")
                return

        self.station_nwp_data = {}

        for _, row in self.stations_df_master.iterrows():
            station_id = str(row['number'])
            lat, lon = row['lat'], row['lon']

            # Step 1: 经纬度插值
            if self.cli_choose == 'bilinear':
                interp_data = self.nwp_ds.interp(longitude=lon, latitude=lat, method='linear')
            elif self.cli_choose == 'nearest':
                interp_data = self.nwp_ds.sel(longitude=lon, latitude=lat, method='nearest')
            else:
                raise ValueError(f"Unsupported nwp_choose: {self.cli_choose}")

            # Step 2: 提取变量，并保留 forecast_time 和 step 作为双重索引
            # interp_data[var] 形状: (forecast_time: 2946, step: 3)
            data_dict = {}
            for var in  ['u100', 'v100', 't2m', 'd2m', 'sp', 'ssrd']:
                # 提取后仍是 (forecast_time, step) 的 2D 数组
                data_dict[var] = interp_data[var].values.ravel()  # 展平

            # 构造 MultiIndex: (forecast_time, step)
            idx = pd.MultiIndex.from_product([
                interp_data['forecast_time'].values,
                interp_data['step'].values,
            ], names=['forecast_time', 'step']
            )

            # 构造 DataFrame
            df_nwp = pd.DataFrame(data_dict, index=idx)

            # （可选）添加 valid_time 作为一列，方便查询
            #df_nwp['valid_time'] = df_nwp.index.get_level_values('forecast_time') + df_nwp.index.get_level_values('step')
            #df_nwp = df_nwp.reset_index().set_index('valid_time')  # 如果你想以 valid_time 为主索引，但仍保留 forecast_time 和 step 列
            # 或者你也可以保留 MultiIndex，不 reset_index

            # 存入字典
            self.station_nwp_data[station_id] = df_nwp
        self.nwp_ds.close()
        del self.nwp_ds



        # 创建保存目录（如果不存在）
        nwp_save_dir.mkdir(parents=True, exist_ok=True)

        # 遍历 self.station_nwp_data 中的每一个站点
        for station_id, df in self.station_nwp_data.items():
            # 重置索引，将 forecast_time 和 step 变为普通列（便于保存）
            df_reset = df.reset_index()

            # 构造文件名：{station_id}.csv
            file_path = nwp_save_dir/f"{station_id}.csv"

            # 保存为 CSV
            df_reset.to_csv(file_path, index=False, date_format='%Y-%m-%d %H:%M:%S')

            print(f"站点 {station_id} 的NWP数据已保存至: {file_path}")


    def _split_stations(self, holdout_split, seed):
        station_ids = self.all_stations['number'].unique().tolist()
        random.Random(seed).shuffle(station_ids)
        holdout_count = int(len(station_ids) * holdout_split)
        self.holdout_station_ids, self.train_station_ids = station_ids[:holdout_count], station_ids[holdout_count:]

    def _select_data_by_mode(self, mode, data_split):
        if mode == 'test_station':
            active_station_ids = self.holdout_station_ids
            self.power_df_split = {
                station_id: self.all_power[station_id]
                for station_id in active_station_ids
                if station_id in self.all_power
}
            self.stations_df = self.all_stations[self.all_stations['number'].isin(active_station_ids)]
        else:
            active_station_ids = self.train_station_ids
            power_df_for_time_split = {
                station_id: self.all_power[station_id]
                for station_id in active_station_ids
                if station_id in self.all_power
}
            for station_id in active_station_ids:
                # 获取该站点的有效时间序列（去除 NaN）
                series = power_df_for_time_split[station_id].fillna(0)
                n_valid = len(series)
                if n_valid == 0:
                    raise ValueError(f"Station {station_id} has no valid data.")
                train_end_i = int(n_valid * data_split[0])
                val_end_i = int(n_valid * (data_split[0] + data_split[1]))

                if mode == 'train':
                    selected_series = series.iloc[:train_end_i]
                elif mode == 'val':
                    selected_series = series.iloc[train_end_i:val_end_i]
                elif mode == 'test_time':
                    selected_series = series.iloc[val_end_i:]
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                self.power_df_split[station_id] = selected_series
            self.stations_df = self.all_stations[self.all_stations['number'].isin(active_station_ids)]
        if self.mode == 'train':
            # 初始化 scalers 字典
            self.scalers = {}
            for var in self.climate_features:  # 假设 self.climate_features = ['u100', 'v100', 'sp', 'ssrd', ...]
                self.scalers[var] = {'mean': 0.0, 'std': 1.0} if self.normalization == 'standardization' else {
                    'min': 0.0, 'max': 1.0}
            all_values = {var: [] for var in self.climate_features}
            train_station_numbers = self.stations_df['number'].tolist()
            #train_time_index = self.time_index  # DatetimeIndex
            for station_num in train_station_numbers:
                if station_num not in self.all_era5:
                    continue
                df_climate = self.all_era5[station_num]
                # 筛选时间范围
                train_time_index = self.power_df_split[station_num].index
                df_filtered = df_climate[df_climate.index.isin(train_time_index)]
                # 提取每个变量的值
                for var in self.climate_features:
                    if var in df_filtered.columns:
                        values = df_filtered[var].dropna().values
                        all_values[var].extend(values)
                # 转为 numpy 数组以便计算统计量
            for var in self.climate_features:
                if len(all_values[var]) == 0:
                    raise ValueError(f"No climate data found for variable '{var}' in training stations and time range.")
                data = np.array(all_values[var])

                if self.normalization == 'standardization':
                    mean_val = data.mean()
                    std_val = data.std()
                    self.scalers[var] = {'mean': mean_val.item(), 'std': std_val.item()}
                elif self.normalization == 'min_max':
                    min_val = data.min()
                    max_val = data.max()
                    self.scalers[var] = {'min': min_val.item(), 'max': max_val.item()}
                else:
                    raise ValueError(f"Unsupported normalization method: {self.normalization}")
            print(f"Normalization scalers computed for mode='{self.mode}': {self.scalers}")
        else:
            # 非训练模式，应已加载 scalers（或由训练模式提供）
            print(f"Using pre-computed scalers in mode='{self.mode}': {getattr(self, 'scalers', 'Not found')}")


    def normalize_data(self):
        # 存放归一化后的结果
        normalized_climate_data = {}
        normalized_nwp_data = {}

        # --- 处理 station_climate_data ---
        for station_id, df in self.all_era5.items():
            if df.empty:
                normalized_climate_data[station_id] = df.copy()
                continue

            df_norm = df.copy()

            for var_name in self.climate_features:
                if var_name in self.scalers:
                    scaler = self.scalers[var_name]
                if self.normalization == 'standardization':
                    mean = scaler['mean']
                    std = scaler['std']
                    eps = 1e-8
                    df_norm[var_name] = (df_norm[var_name] - mean) / (std + eps)

                elif self.normalization == 'min_max':
                    min_val = scaler.get('min')  # 使用 get 更安全
                    max_val = scaler.get('max')
                    eps = 1e-8
                    df_norm[var_name] = (df_norm[var_name] - min_val) / (max_val - min_val + eps)
                else:
                    raise ValueError(f"Unsupported normalization method: {self.normalization}")

            normalized_climate_data[station_id] = df_norm
        if self.future_climate_source != 'NWP':
            return normalized_climate_data,None
        # --- 处理 station_nwp_data ---
        for station_id, df in self.all_nwp.items():
            if df.empty:
                normalized_nwp_data[station_id] = df.copy()
                continue

            df_norm = df.copy()

            for var_name in self.climate_features:
                scaler = self.scalers[var_name]

                if self.normalization == 'standardization':
                    mean = scaler['mean']
                    std = scaler['std']
                    eps = 1e-8
                    df_norm[var_name] = (df_norm[var_name] - mean) / (std + eps)

                elif self.normalization == 'min_max':
                    min_val = scaler.get('min')
                    max_val = scaler.get('max')
                    if min_val is None or max_val is None:
                        raise ValueError(f"Missing 'min' or 'max' for {var_name} in scalers for min-max normalization.")
                    eps = 1e-8
                    df_norm[var_name] = (df_norm[var_name] - min_val) / (max_val - min_val + eps)
                else:
                    raise ValueError(f"Unsupported normalization method: {self.normalization}")

            normalized_nwp_data[station_id] = df_norm

        return normalized_climate_data, normalized_nwp_data

    def _create_samples_index(self):
        samples = []
        for station_id, series in self.power_df_split.items():
            # 只处理在 stations_df 中注册的站点
            if station_id not in self.stations_df['number'].values:
                continue

            total_len = len(series)
            max_start_idx = total_len - self.history_len - self.pred_len
            if max_start_idx <= 0:
                continue  # 数据太短，无法生成样本

            for i in range(max_start_idx):
                samples.append((station_id, i))

        return samples

    def _get_climate_slice(self, station_info, start_time, end_time):
        lon = station_info['lon']
        lat = station_info['lat']

        # 时间裁剪
        ds_time = self.climate_ds.sel(valid_time=slice(start_time, end_time))

        if self.cli_choose == 'nearest':
            result = ds_time.sel(longitude=lon, latitude=lat, method='nearest')
        elif self.cli_choose == 'bilinear':
            result = ds_time.interp(longitude=lon, latitude=lat, method='linear')
        else:
            raise ValueError(f"Unsupported cli_choose: {self.cli_choose}. Use 'nearest' or 'bilinear'.")

        return result

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        station_id, start_idx = self.samples[idx]
        hist_end_idx = start_idx + self.history_len
        self.time_index = self.power_df_split[station_id].index
        future_start_time = self.time_index[hist_end_idx]
        future_end_time = self.time_index[hist_end_idx + self.pred_len]

        hist_power_series = self.power_df_split[station_id].iloc[start_idx:hist_end_idx]
        future_power_target = self.power_df_split[station_id].iloc[hist_end_idx:hist_end_idx + self.pred_len].values
        # 2. ==================== 计算 info 标志 (逻辑不变) ====================
        zero_ratio_hist = (hist_power_series == 0).sum() / len(hist_power_series)
        zero_ratio_future = (future_power_target == 0).sum() / len(future_power_target)
        # 判断是否任一序列的零值占比超过 1/3
        info = 0 if zero_ratio_hist > 1 / 3 or zero_ratio_future > 1 / 3 else 1
        # else:
        #     if self.is_split_hard:
        #         mu_h = np.mean(hist_power_series)  # 必须知道这个值！
        #         info = np.mean(np.abs(future_power_target - mu_h))
        #     else:
        #         info = 1

        # 3. ==================== 准备数值特征 (不再拼接时间特征) ====================
        if self.all_era5 is not None:
            hist_start_time = self.time_index[start_idx]
            hist_end_time = self.time_index[hist_end_idx]
            climate_df = self.all_era5[station_id]  # climate_df.index 是 valid_time
            climate_df = climate_df[self.climate_features]
            mask = (climate_df.index >= hist_start_time) & (climate_df.index < hist_end_time)
            selected_data = climate_df.loc[mask]
            hist_climate  = selected_data.values
            if self.use_time_mask:
                # 1. 生成左闭右开的时间序列：[hist_start_time, hist_end_time)
                time_index = pd.date_range(start=hist_start_time, end=hist_end_time, freq='h', inclusive='left')  # 24个时间点

                # 2. 提取 月、日、时，构造 (24, 3) 的时间特征
                time_features = np.stack([time_index.month.values/12, time_index.day.values/30, time_index.hour.values/24], axis=1)

                hist_climate= np.concatenate([hist_climate, time_features], axis=1)



        if self.future_climate_source == 'ERA5':
            if self.all_era5 is not None:
                climate_df = self.all_era5[station_id]  # climate_df.index 是 valid_time
                climate_df = climate_df[self.climate_features]
                mask = (climate_df.index >=future_start_time) & (climate_df.index < future_end_time)
                selected_data = climate_df.loc[mask]
                future_climate = selected_data.values
                if self.use_time_mask:
                    # 1. 生成左闭右开的时间序列：[hist_start_time, hist_end_time)
                    time_index = pd.date_range(start=future_start_time, end=future_end_time, freq='h',
                                               inclusive='left')  # 24个时间点

                    # 2. 提取 月、日、时，构造 (24, 3) 的时间特征
                    time_features = np.stack([time_index.month.values/12, time_index.day.values/30, time_index.hour.values/24], axis=1)

                    future_climate = np.concatenate([future_climate, time_features], axis=1)

        elif self.future_climate_source == 'NWP':
            if self.all_nwp is not None and station_id in self.all_nwp:
                climate_df = self.all_nwp[station_id]
                climate_df = climate_df[self.climate_features]
                issuance_hours = [0, 6, 12, 18]
                pred_start_dt = future_start_time.to_pydatetime()

                base_date = pred_start_dt.date()
                base_hour = max([h for h in issuance_hours if h < pred_start_dt.hour] or [-1])
                if base_hour == -1:
                    base_date -= timedelta(days=1)
                    base_hour = 18
                latest_issuance_time = pd.Timestamp(f"{base_date} {base_hour}:00")

                forecast_times_to_check = pd.to_datetime([latest_issuance_time - timedelta(hours=6*i) for i in range(self.nwp_forecasts_to_use)])[-1]

                #time_slice = slice(future_start_time, future_end_time)
                # 计算目标 step 范围
                start_step = future_start_time - forecast_times_to_check
                end_step = future_end_time - forecast_times_to_check

                # 检查单个时间点是否存在
                if forecast_times_to_check in climate_df.index and not climate_df.loc[forecast_times_to_check].isnull().any().any():
                    # 存在：正常提取该时间点的数据（注意 .loc[[t]] 返回 DataFrame）
                    sub_df = climate_df.loc[forecast_times_to_check]  # 保持为 DataFrame
                    steps = sub_df.index  # TimedeltaIndex

                    # 筛选 step 在 [start_step, end_step) 区间内的数据
                    step_mask = (steps >= start_step) & (steps < end_step)
                    valid_data = sub_df[step_mask]
                    future_climate = valid_data.values
                    if self.use_time_mask:
                        # 1. 生成左闭右开的时间序列：[hist_start_time, hist_end_time)
                        time_index = forecast_times_to_check + valid_data.index

                        # 2. 提取 月、日、时，构造 (24, 3) 的时间特征
                        time_features = np.stack([time_index.month.values/12, time_index.day.values/30, time_index.hour.values/24], axis=1)

                        future_climate = np.concatenate([future_climate, time_features], axis=1)
                else:
                    print(
                        f"⚠️  警告: 站点 {station_id} 在时间 {future_start_time} 至 {future_end_time} 范围内没有可用的NWP数据，正在使用ERA5数据替代...")
                    climate_df = self.all_era5[station_id]  # climate_df.index 是 valid_time
                    climate_df = climate_df[self.climate_features]
                    mask = (climate_df.index >= future_start_time) & (climate_df.index < future_end_time)
                    selected_data = climate_df.loc[mask]
                    future_climate = selected_data.values
                    future_climate = future_climate.reshape(self.pred_len // 3, 3, len(self.climate_features)).mean(axis=1)
                    #era5模拟nwp数据时增加噪声
                    T, F = future_climate.shape

                    base_std = 0.01
                    growth_factor = 1.06  # 每3小时误差增大约6%
                    max_std_cap = 0.25  # 上限，防止过扰动

                    t_steps = np.arange(T)
                    noise_stds = base_std * (growth_factor ** t_steps)
                    noise_stds = np.clip(noise_stds, a_min=None, a_max=max_std_cap)  # 或用 np.minimum

                    noise = np.random.normal(loc=0.0, scale=noise_stds[:, None], size=(T, F))
                    future_climate = np.clip(future_climate + noise, 0.0, 1.0)

                    if self.use_time_mask:
                        # 1. 生成左闭右开的时间序列：[hist_start_time, hist_end_time)
                        indices_to_select = list(range(1, len(selected_data), 3))  # [1, 4, 7, 10, ...]

                        time_index = selected_data.index[indices_to_select]

                        # 2. 提取 月、日、时，构造 (24, 3) 的时间特征
                        time_features = np.stack([time_index.month.values/12, time_index.day.values/30, time_index.hour.values/24], axis=1)

                        future_climate = np.concatenate([future_climate, time_features], axis=1)
            else:
                climate_df = self.all_era5[station_id]  # climate_df.index 是 valid_time
                climate_df = climate_df[self.climate_features]
                mask = (climate_df.index >= future_start_time) & (climate_df.index < future_end_time)
                selected_data = climate_df.loc[mask]
                future_climate = selected_data.values
                future_climate = future_climate.reshape(self.pred_len // 3, 3, len(self.climate_features)).mean(axis=1)
                # era5模拟nwp数据时增加噪声
                T, F = future_climate.shape

                base_std = 0.01
                growth_factor = 1.06  # 每3小时误差增大约6%
                max_std_cap = 0.25  # 上限，防止过扰动

                t_steps = np.arange(T)
                noise_stds = base_std * (growth_factor ** t_steps)
                noise_stds = np.clip(noise_stds, a_min=None, a_max=max_std_cap)  # 或用 np.minimum

                noise = np.random.normal(loc=0.0, scale=noise_stds[:, None], size=(T, F))
                future_climate = np.clip(future_climate + noise, 0.0, 1.0)

                if self.use_time_mask:
                    # 1. 生成左闭右开的时间序列：[hist_start_time, hist_end_time)
                    indices_to_select = list(range(1, len(selected_data), 3))  # [1, 4, 7, 10, ...]

                    time_index = selected_data.index[indices_to_select]

                    # 2. 提取 月、日、时，构造 (24, 3) 的时间特征
                    time_features = np.stack(
                        [time_index.month.values / 12, time_index.day.values / 30, time_index.hour.values / 24], axis=1)

                    future_climate = np.concatenate([future_climate, time_features], axis=1)


        # 4. ==================== 准备独立的时间特征 (x_mark) ===================
        hist_power = hist_power_series.values.reshape(-1, 1)
        hist_input = np.concatenate([hist_power, hist_climate], axis=-1)
        target = future_power_target

        hist_time_index = pd.date_range(start=hist_start_time, periods=self.history_len, freq=self.freq)
        x_mark_enc = self.add_time_features(hist_time_index, self.timeenc, self.freq)

        # --- 未来时间特征 (x_mark_dec) ---
        label_len = getattr(self, 'label_len', self.history_len)  # 如果没有label_len，就用history_len作为近似
        dec_start_time = self.time_index[start_idx + self.history_len - label_len]
        future_time_index = pd.date_range(start=dec_start_time, periods=label_len + self.pred_len, freq=self.freq)
        x_mark_dec = self.add_time_features(future_time_index, self.timeenc, self.freq)

        # --- 将 NumPy 数组转换为张量 ---
        x_mark_enc_tensor = torch.FloatTensor(x_mark_enc)
        x_mark_dec_tensor = torch.FloatTensor(x_mark_dec)

        # base_return = [torch.FloatTensor(hist_input), torch.FloatTensor(future_climate), torch.FloatTensor(target),info]

        data_dict = {
            'x_enc': torch.FloatTensor(hist_input),
            'target': torch.FloatTensor(target),
            'x_mark_enc': x_mark_enc_tensor,
            'x_mark_dec': x_mark_dec_tensor,
            'x_dec_future': torch.FloatTensor(future_climate),
            'info': info
        }

        return data_dict
