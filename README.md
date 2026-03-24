# WPF-Bench

A lightweight PyTorch benchmark for wind power forecasting with multiple backbones.

## Files

- `train.py`: training entry
- `dataset_global.py`: dataset loading and preprocessing
- `model.py`: model wrapper and feature fusion
- `models/`: forecasting backbones
- `layers/`: shared model layers
- `diffusion_models/`: diffusion-related modules
- `run.sh`: batch experiment launcher

## Install

```bash
pip install -r requirements.txt
```

## Data

This project expects external wind power and climate datasets configured through `config.py`.  
For reliable runs, pass `--data_regions` explicitly instead of relying on historical defaults.

## Quick Start

Minimal startup check:

```bash
python train.py --epochs 0 --data_regions D1 --future_climate_strategy none --future_climate_source ERA5 --forecasting_model TimesNet --device cpu --batch_size 1 --num_workers 0
```

