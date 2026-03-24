
import torch
from pathlib import Path

# --- Project Paths ---
project_root = Path(__file__).resolve().parent.parent.parent
data_root = project_root / "dataset"
benchmark_root = project_root / "benchmark" / "wind_prediction"

# --- Data Source ---
data_regions = ["D1"]
climate_data_dir = data_root / "ERA5"

# --- Future Climate Data Source ---
# 'ERA5' or 'NWP'
future_climate_source = 'NWP'
# Path to the root directory of NWP data
nwp_data_path = str(data_root / "NWP" / "D1")
# The interval in hours between NWP forecast points (e.g., 3 for 3-hourly forecasts)
nwp_forecast_interval_hours = 3
# How many recent NWP forecast issuances to look back for data
nwp_forecasts_to_use = 1

# --- Output Paths ---
output_dir = benchmark_root / "output"
checkpoint_dir = output_dir / "checkpoints"
log_dir = benchmark_root / "logs"

# --- Data Preprocessing & Splitting Defaults ---
grid_strategy = 'nearest'
#climate_features = ['u100', 'v100', 't2m', 'd2m', 'sp', 'ssrd']
climate_features = ['u100']
station_holdout_split = 0
data_split = [0.7, 0.1, 0.2]
num_workers=16
# --- Model & Input Strategy ---
# 'none': Use only historical data (power + climate).
# 'time_concat': Concatenate historical and future data (with placeholder) along the time axis.
# 'feature_concat': Project future climate data and concatenate along the feature axis.
future_climate_strategy = 'feature_concat'

# --- Model Hyperparameter Defaults ---
history_seq_len = int(24 * 0.25)
prediction_seq_len =int( 24 * 0.25)
hidden_size = 128
num_layers = 3
dropout = 0.1

# --- Training Setting Defaults ---
device = "cuda:7" if torch.cuda.is_available() and torch.cuda.device_count() > 4 else "cpu"
batch_size = 2048
epochs = 50
learning_rate = 0.001
QICE_bin=10
MQL_bin=20
QICP=80
# Schedulers
loss='MSE'
lr_scheduler = 'plateau'
lr_patience = 5
lr_factor = 0.1
eta_min = 1e-6
t_max = 50

# Create output directories
output_dir.mkdir(parents=True, exist_ok=True)
checkpoint_dir.mkdir(exist_ok=True)
log_dir.mkdir(exist_ok=True)
