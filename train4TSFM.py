import numpy as np
import torch
from torch.nn.functional import bilinear
from torch.utils.data import DataLoader
import time
import logging
import argparse
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from model4TSFM import ModelFramework
import config
from dataset4TSFM import WindPowerDataset
from util import get_loss_function, calculate_metrics_global
from tqdm import tqdm
import json
from util import EarlyStopping
import numbers
import os
from utils.tools import load_content
import io
import sys

# Configure logging to save to a file and print to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(config.log_dir / "train.log"),
        logging.StreamHandler()
    ]
)

def try_load_checkpoint_for_model(path, model, map_location=None):
    """Try load a model checkpoint file into model.
    Returns True if loaded successfully, False otherwise.
    Handles two common formats:
      - a dict containing 'model_state_dict'
      - a raw state_dict (mapping parameter->tensor)
    """
    if path is None or not os.path.exists(path):
        return False
    try:
        ckpt = torch.load(path, map_location=map_location)
    except Exception as e:
        logging.warning(f"Failed to load checkpoint {path}: {e}")
        return False

    # If it's a wrapped checkpoint
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model_state = ckpt['model_state_dict']
    elif isinstance(ckpt, dict) and all(isinstance(k, str) for k in ckpt.keys()):
        # Heuristic: treat as raw state_dict
        model_state = ckpt
    else:
        logging.warning(f"Unrecognized checkpoint structure at {path}; skipping model load.")
        return False

    try:
        model.load_state_dict(model_state)
        logging.info(f"Loaded model weights from {path}")
        return True
    except Exception as e:
        logging.warning(f"Failed to load state_dict from {path}: {e}")
        return False


def try_resume_training_checkpoint(path, model, optimizer=None, scheduler=None, device=None):
    """Load training checkpoint (latest) and restore model, optimizer, scheduler, epoch, best_val_loss.
    Returns a tuple (restored, start_epoch, best_val_loss)
    where restored is True/False.
    """
    if path is None or not os.path.exists(path):
        return False, 0, float('inf')

    try:
        ckpt = torch.load(path, map_location=device)
    except Exception as e:
        logging.warning(f"Failed to load training checkpoint {path}: {e}")
        return False, 0, float('inf')

    # model
    if 'model_state_dict' in ckpt:
        try:
            model.load_state_dict(ckpt['model_state_dict'])
            logging.info("Restored model weights from latest checkpoint.")
        except Exception as e:
            logging.warning(f"Failed to restore model weights from training checkpoint: {e}")

    # optimizer
    if optimizer is not None and 'optimizer_state_dict' in ckpt and ckpt['optimizer_state_dict'] is not None:
        try:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            logging.info("Restored optimizer state from latest checkpoint.")
        except Exception as e:
            logging.warning(f"Failed to restore optimizer state: {e}")

    # scheduler
    if scheduler is not None and 'scheduler_state_dict' in ckpt and ckpt['scheduler_state_dict'] is not None:
        try:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            logging.info("Restored scheduler state from latest checkpoint.")
        except Exception as e:
            logging.warning(f"Failed to restore scheduler state: {e}")

    start_epoch = ckpt.get('epoch', 0) + 1
    best_val_loss = ckpt.get('best_val_loss', float('inf'))
    logging.info(f"Resuming training from epoch {start_epoch}; best_val_loss={best_val_loss}")

    return True, start_epoch, best_val_loss


def format_metrics_for_logging(results: dict):
    out = {}
    for k, v in results.items():
        if v is None:
            out[k] = 'None'
        else:
            try:
                if isinstance(v, numbers.Number):
                    out[k] = f"{float(v):.4f}"
                else:
                    out[k] = str(v)
            except Exception:
                out[k] = str(v)
    return out


def run_epoch(model, dataloader, optimizer, loss_fn, device, is_training, grad_clip_norm, strategy,
              future_climate_source):
    model.train() if is_training else model.eval()
    total_loss = 0
    start_time = time.time()
    all_predictions = []
    all_targets = []
    all_infos = []

    # 智能禁用tqdm：如果输出不是一个终端（例如，重定向到文件），则禁用进度条以保持日志整洁
    disable_tqdm = not sys.stdout.isatty()
    data_iter = tqdm(dataloader, desc="Training" if is_training else "Evaluating", leave=False, disable=disable_tqdm)

    with torch.set_grad_enabled(is_training):
        for batch in data_iter:
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device)

            predictions = model(batch)

            targets = batch['target']
            info = batch['info']
            x_enc = batch['x_enc']
            loss = loss_fn(predictions, targets, info)

            if is_training:
                if not args.forecasting_model == 'MEAN' and not args.forecasting_model == 'Naive':
                    optimizer.zero_grad()
                    loss.backward()
                    if grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                    optimizer.step()

            total_loss += loss.item()
            # 将当前 batch 的结果移到 CPU 并转为 numpy，同时保留 info 掩码
            all_predictions.append(predictions.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
            all_infos.append(info.detach().cpu().numpy())

            # 更新进度条：显示当前 loss 和处理速度
            data_iter.set_postfix({
                'loss': f'{loss.item():.4f}',
                'speed': f'{len(x_enc) / (time.time() - start_time + 1e-8):.2f} samples/s'
            })

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_infos = np.concatenate(all_infos, axis=0)

    # 只保留 info == 1 的样本（有效样本）
    valid_mask = all_infos.flatten() == 1
    valid_preds = all_predictions[valid_mask]
    valid_targets = all_targets[valid_mask]

    # 计算全局指标（仅在有效样本上）
    if len(valid_preds) > 0:
        avg_mae, avg_mse, avg_smape, r2 = calculate_metrics_global(valid_preds, valid_targets, 0)
    else:
        avg_mae = avg_mse = avg_smape = r2 = 0.0

    avg_loss = total_loss / len(dataloader) * 100

    duration = time.time() - start_time

    # 更新最终进度条状态
    phase = "Train" if is_training else "Eval"
    data_iter.close()
    tqdm.write(f"[{phase}] Loss: {avg_loss:.4f}, MAE: {avg_mae:.4f}, MSE: {avg_mse:.4f}, "
               f"SMAP: {avg_smape:.4f}, R²: {r2:.4f}, Time: {duration:.2f}s")

    return avg_loss, avg_mae, avg_mse, duration, avg_smape, r2


def main(args):
    # set utf-8 wrappers for stdout/stderr to avoid chinese garbling in logs
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    except Exception:
        # Not critical on some environments
        pass

    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    logging.info(f"Using device: {args.device}")
    logging.info(f"Run arguments: {args}")

    # --- 1. dataset / dataloader ---
    common_args = {
        'history_len': args.history_len,
        'pred_len': args.prediction_len,
        'label_len': args.label_len,
        'climate_features': args.climate_features,
        'data_split': args.data_split,
        'station_holdout_split': args.station_holdout_split,
        'future_climate_strategy': args.future_climate_strategy,
        'future_climate_source': args.future_climate_source,
        'nwp_data_path': args.nwp_data_path,
        'nwp_forecast_interval_hours': args.nwp_forecast_interval_hours,
        'nwp_forecasts_to_use': args.nwp_forecasts_to_use,
        'cli_choose': args.cli_choose,
        'normalization': args.normalization,
        'embed': args.embed,
        'freq': args.freq,
        'percent': args.percent,
        'forecasting_model': args.forecasting_model,
        'use_time_mask': args.use_time_mask,
        'args': args,
        'data_regions': args.data_regions
    }

    # details for experiment path
    setting = '{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}'.format(
        getattr(args, 'task', 'Task'),
        '_'.join(common_args['data_regions']),
        getattr(args, 'forecasting_model', 'Model'),
        common_args['percent'],
        '_'.join(common_args['climate_features']),
        common_args['history_len'],
        common_args['pred_len'],
        common_args['label_len'],
        getattr(args, 'hidden_size', 0),
        common_args['future_climate_strategy'],
        common_args['future_climate_source'],
        common_args['nwp_forecast_interval_hours']
    )

    train_dataset = WindPowerDataset(mode='train', **common_args)
    val_dataset = WindPowerDataset(mode='val', scalers=train_dataset.scalers, **common_args)
    test_time_dataset = WindPowerDataset(mode='test_time', scalers=train_dataset.scalers, **common_args)
    test_station_dataset = WindPowerDataset(mode='test_station', scalers=train_dataset.scalers, **common_args)

    logging.info(f"Train stations: {len(train_dataset.train_station_ids)}, Holdout stations: {len(train_dataset.holdout_station_ids)}")
    logging.info(f"Sample counts: Train={len(train_dataset)}, Val={len(val_dataset)}, Test (Time)={len(test_time_dataset)}, Test (Station)={len(test_station_dataset)}")
    if args.future_climate_source == 'NWP':
        logging.info(f"NWP mode enabled. Max possible NWP points per sample: {train_dataset.max_nwp_points}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    test_time_loader = DataLoader(test_time_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    test_station_loader = DataLoader(test_station_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)

    # --- checkpoint paths ---
    exp_dir = os.path.join(args.checkpoints, setting)
    os.makedirs(exp_dir, exist_ok=True)
    checkpoint_path = os.path.join(exp_dir, "latest_checkpoint.pth")
    best_checkpoint_path = os.path.join(exp_dir, "best_model.pth")

    # --- model init ---
    num_climate_features = len(args.climate_features)
    if args.use_time_mask:
        num_climate_features=num_climate_features+3
    if args.history_climate_strategy == 1:
        base_feature_size = 1 + num_climate_features
    else:
        base_feature_size = 1
    base_feature_size = 1 + num_climate_features if args.history_climate_strategy == 1 else 1

    model_constructor_args = {
        'forecasting_model': args.forecasting_model,
        'h_strategy': args.history_climate_strategy,
        'f_strategy': args.future_climate_strategy,
        'pred_len': args.prediction_len,
        'hist_len': args.history_len,
        'base_feature_size': base_feature_size,
        'num_climate_features': num_climate_features,
        'max_nwp_points': train_dataset.max_nwp_points,
        'args': args
    }
    print("hist_len:", model_constructor_args["hist_len"])
    print("pred_len:", model_constructor_args["pred_len"])
    print("args.seq_len:", args.seq_len)
    print("args.pred_len:", args.pred_len)
    model = ModelFramework(**model_constructor_args)
    loss_fn = get_loss_function(args.loss)

    # move model to device BEFORE loading weights to avoid device mismatch
    device = torch.device(args.device if torch.cuda.is_available() and 'cuda' in args.device else 'cpu')
    model.to(device)

    # external pretrained path (optional)
    ext_ckpt_path = getattr(args, 'pretrain_model_path', None)

    # -------------------- Task Controller --------------------
    if args.task_name == 'standard_training':
        # Try loading external or local best/latest for initialization
        _loaded_ext = False
        if ext_ckpt_path and os.path.exists(ext_ckpt_path):
            _loaded_ext = try_load_checkpoint_for_model(ext_ckpt_path, model, map_location=device)

        if not _loaded_ext:
            # prefer best checkpoint first, else latest
            if os.path.exists(best_checkpoint_path):
                try_load_checkpoint_for_model(best_checkpoint_path, model, map_location=device)
            elif os.path.exists(checkpoint_path):
                try_load_checkpoint_for_model(checkpoint_path, model, map_location=device)

        # optimizer & scheduler
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.t_max, eta_min=args.eta_min) if args.lr_scheduler == 'cosine' else ReduceLROnPlateau(optimizer, 'min', factor=args.lr_factor, patience=args.lr_patience)

        logging.info(f"Model initialized with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.")

        # resume training state if latest checkpoint exists (restore model/optimizer/scheduler/epoch/best_loss)
        resumed, start_epoch, best_val_loss = try_resume_training_checkpoint(checkpoint_path, model, optimizer, scheduler, device)
        if not resumed:
            start_epoch = 0
            best_val_loss = float('inf')

        run_args = {'strategy': args.future_climate_strategy, 'future_climate_source': args.future_climate_source}
        best_val_mse = float('inf')
        best_epoch = -1
        best_epoch_results = None
        early_stopping = EarlyStopping(patience=args.early_stopping, verbose=True)

        # --- 1. 初始化统计列表 ---
        epoch_iter_times = []  # 用于保存每个 epoch 的平均 iter 耗时
        for epoch in range(start_epoch, args.epochs):
            logging.info(f"--- Epoch {epoch + 1}/{args.epochs} ---")

            train_loss, train_mae, train_mse, train_dur, train_smape, train_r2 = run_epoch(model, train_loader, optimizer, loss_fn, device, True, args.grad_clip_norm, **run_args)
            logging.info(f"Train         : Loss={train_loss:.4f}, MAE={train_mae:.4f} ({train_dur:.2f}s)")

            # --- 3. 计算并打印当前 Epoch 的平均速度 (ms/iter) ---
            # 逻辑参考：平均耗时 = 总耗时 / iter总数
            # 1秒 = 1000毫秒
            num_iters = len(train_loader)
            if num_iters > 0:
                avg_iter_time_ms = (train_dur / num_iters) * 1000
                epoch_iter_times.append(avg_iter_time_ms)

                logging.info(f"Train         : Loss={train_loss:.4f}, MAE={train_mae:.4f} ({train_dur:.2f}s)")
                # 仿照你提供的截图格式打印
                logging.info(f"Epoch {epoch + 1} 平均速度: {avg_iter_time_ms:.2f} ms/iter")

            val_loss, val_mae, val_mse, val_dur, val_smape, val_r2 = run_epoch(model, val_loader, None, loss_fn, device, False, 0, **run_args)
            logging.info(f"Val           : Loss={val_loss:.4f}, MAE={val_mae:.4f} ({val_dur:.2f}s)")

            # optional test eval
            if len(test_time_loader) > 0:
                test_loss, test_mae1, test_mse1, test_dur, test_smape1, test_r21 = run_epoch(model, test_time_loader, None, loss_fn, device, False, 0, **run_args)
                logging.info(f"Test (Time)   : Loss={test_loss:.4f}, MAE={test_mae1:.4f} ({test_dur:.2f}s)")

            if len(test_station_loader) > 0:
                test_loss, test_mae2, test_mse2, test_dur, test_smape2, test_r22 = run_epoch(model, test_station_loader, None, loss_fn, device, False, 0, **run_args)
                logging.info(f"Test (Station): Loss={test_loss:.4f}, MAE={test_mae2:.4f} ({test_dur:.2f}s)")

            # save intermediate checkpoint (latest)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'best_val_loss': best_val_loss
            }, checkpoint_path)

            # --- 5. 打印累计平均速度 (包含第 1 个 Epoch) ---
            if len(epoch_iter_times) >= 1:
                total_avg_speed = np.mean(epoch_iter_times)
                logging.info(f"目前所有 Epoch 累计平均速度: {total_avg_speed:.2f} ms/iter")

            # early stop and best model handling
            early_stopping(val_mse, model)

            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                best_epoch_results = {
                    'epoch': epoch + 1,
                    'train_mae': train_mae,
                    'train_mse': train_mse,
                    'train_smape': train_smape,
                    'train_r2': train_r2,
                    'val_mae': val_mae,
                    'val_mse': val_mse,
                    'val_smape': val_smape,
                    'val_r2': val_r2,
                    'test_time_mae': test_mae1 if 'test_mae1' in locals() else None,
                    'test_time_mse': test_mse1 if 'test_mse1' in locals() else None,
                    'test_time_smape': test_smape1 if 'test_smape1' in locals() else None,
                    'test_time_r2': test_r21 if 'test_r21' in locals() else None,
                    'test_station_mae': test_mae2 if 'test_mae2' in locals() else None,
                    'test_station_mse': test_mse2 if 'test_mse2' in locals() else None,
                    'test_station_smape': test_smape2 if 'test_smape2' in locals() else None,
                    'test_station_r2': test_r22 if 'test_r22' in locals() else None,
                }

            # scheduler step
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_mse)
            else:
                scheduler.step()

            # save best model (state_dict only)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                torch.save(model.state_dict(), best_checkpoint_path)
                logging.info(f"Validation improved. Best model saved at {best_checkpoint_path}")

            if early_stopping.early_stop:
                logging.info(f"Early stopping triggered after {epoch + 1} epochs.")
                break

        # load best model for final evaluation
        if os.path.exists(best_checkpoint_path):
            try:
                model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
                logging.info("Loaded best model for final evaluation.")
            except Exception as e:
                logging.warning(f"Failed to load best model for final eval: {e}")

    elif args.task_name == 'zero_shot_forecasting':
        # Zero-shot: DO NOT train. Only evaluate. Must be in eval mode.
        logging.info(f"Starting 'zero_shot_forecasting' workflow for {args.forecasting_model}...")

        # Try external -> local best -> local latest for initialization
        loaded = False
        if ext_ckpt_path and os.path.exists(ext_ckpt_path):
            loaded = try_load_checkpoint_for_model(ext_ckpt_path, model, map_location=device)
        if not loaded:
            if os.path.exists(best_checkpoint_path):
                loaded = try_load_checkpoint_for_model(best_checkpoint_path, model, map_location=device)
        if not loaded and os.path.exists(checkpoint_path):
            loaded = try_load_checkpoint_for_model(checkpoint_path, model, map_location=device)

        if not loaded:
            logging.warning("Zero-shot: no checkpoint loaded; using initialized model weights (likely poor).")

        model.eval()
        run_args = {'strategy': args.future_climate_strategy, 'future_climate_source': args.future_climate_source}

        val_loss, val_mae, val_mse, val_dur, val_smape, val_r2 = run_epoch(model, val_loader, None, loss_fn, device, False, 0, **run_args)
        logging.info(f"Val           : Loss={val_loss:.4f}, MAE={val_mae:.4f} ({val_dur:.2f}s)")

        if len(test_time_loader) > 0:
            test_loss, test_mae1, test_mse1, test_dur, test_smape1, test_r21 = run_epoch(model, test_time_loader, None, loss_fn, device, False, 0, **run_args)
            logging.info(f"Test (Time)   : Loss={test_loss:.4f}, MAE={test_mae1:.4f} ({test_dur:.2f}s)")

        if len(test_station_loader) > 0:
            test_loss, test_mae2, test_mse2, test_dur, test_smape2, test_r22 = run_epoch(model, test_station_loader, None, loss_fn, device, False, 0, **run_args)
            logging.info(f"Test (Station): Loss={test_loss:.4f}, MAE={test_mae2:.4f} ({test_dur:.2f}s)")

        best_epoch_results = {
            'epoch': 0,
            'train_mae': None,
            'train_mse': None,
            'train_smape': None,
            'train_r2': None,
            'val_mae': val_mae,
            'val_mse': val_mse,
            'val_smape': val_smape,
            'val_r2': val_r2,
            'test_time_mae': test_mae1 if 'test_mae1' in locals() else None,
            'test_time_mse': test_mse1 if 'test_mse1' in locals() else None,
            'test_time_smape': test_smape1 if 'test_smape1' in locals() else None,
            'test_time_r2': test_r21 if 'test_r21' in locals() else None,
            'test_station_mae': test_mae2 if 'test_mae2' in locals() else None,
            'test_station_mse': test_mse2 if 'test_mse2' in locals() else None,
            'test_station_smape': test_smape2 if 'test_smape2' in locals() else None,
            'test_station_r2': test_r22 if 'test_r22' in locals() else None,
        }

    else:
        raise ValueError(f"Unknown task_name {args.task_name}; supported: 'standard_training', 'zero_shot_forecasting'")

    # -------------------- Save results line --------------------
    if best_epoch_results is not None:
        metrics = format_metrics_for_logging(best_epoch_results)
        args_str = json.dumps(vars(args), separators=(',', ':'))

        line = (
            f"train_mae:{metrics.get('train_mae')},train_mse:{metrics.get('train_mse')},train_smape:{metrics.get('train_smape')},train_r2:{metrics.get('train_r2')},"
            f"val_mae:{metrics.get('val_mae')},val_mse:{metrics.get('val_mse')},val_smape:{metrics.get('val_smape')},val_r2:{metrics.get('val_r2')},"
            f"test_time_mae:{metrics.get('test_time_mae')},test_time_mse:{metrics.get('test_time_mse')},test_time_smape:{metrics.get('test_time_smape')},test_time_r2:{metrics.get('test_time_r2')},"
            f"test_station_mae:{metrics.get('test_station_mae')},test_station_mse:{metrics.get('test_station_mse')},test_station_smape:{metrics.get('test_station_smape')},test_station_r2:{metrics.get('test_station_r2')},"
            f"args:{args_str}"
        )

        # Use args.task_name as key for result directory to avoid confusion with args.task
        if getattr(args, 'task_name', None) is not None:
            result_dir = os.path.join(config.benchmark_root, 'results',args.task, args.task_name, args.future_climate_strategy, args.forecasting_model, args.future_climate_source)
        else:
            result_dir = os.path.join(config.benchmark_root, 'results', args.forecasting_model)
        os.makedirs(result_dir, exist_ok=True)
        result_file = os.path.join(result_dir, f"pred_len{args.prediction_len}.txt")

        with open(result_file, 'a', encoding='utf-8') as f:
            f.write(line.strip() + '')
        logging.info(f"✅ Results appended to: {result_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train LSTM for Wind Power Forecasting")
    parser.add_argument('--task_name', type=str, default='standard_training',
                        help='task name, options:[zero_shot_forecasting]')
    # General args
    parser.add_argument('--device', type=str, default=config.device)
    parser.add_argument('--epochs', type=int, default=config.epochs)
    parser.add_argument('--batch_size', type=int, default=config.batch_size)
    parser.add_argument('--learning_rate', type=float, default=config.learning_rate)
    parser.add_argument('--grad_clip_norm', type=float, default=-1.0)
    parser.add_argument('--task', type=str, default=None)
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # Data args
    parser.add_argument('--history_len', type=int, default=config.history_seq_len)
    parser.add_argument('--prediction_len', type=int, default=config.prediction_seq_len)
    parser.add_argument('--climate_features', nargs='+', default=config.climate_features)
    parser.add_argument('--data_split', type=float, nargs=3, default=config.data_split)
    parser.add_argument('--station_holdout_split', type=float, default=config.station_holdout_split)
    parser.add_argument('--cli_choose', type=str, default='bilinear')
    parser.add_argument('--num_workers', type=int, default=config.num_workers)
    parser.add_argument('--normalization', type=str, default='min_max', choices=['min_max', 'standardization'])


    # Model strategy args
    parser.add_argument('--history_climate_strategy', type=int, default=1, choices=[1, 0])
    parser.add_argument('--future_climate_strategy', type=str, default=config.future_climate_strategy,
                        choices=['none', 'time_concat', 'feature_concat'])
    parser.add_argument('--future_climate_source', type=str, default=config.future_climate_source,
                        choices=['ERA5', 'NWP'])
    parser.add_argument('--nwp_data_path', type=str, default=config.nwp_data_path)
    parser.add_argument('--nwp_forecast_interval_hours', type=int, default=config.nwp_forecast_interval_hours)
    parser.add_argument('--nwp_forecasts_to_use', type=int, default=config.nwp_forecasts_to_use)

    # Model hyperparams
    parser.add_argument('--forecasting_model', type=str, default='PatchTST_GRU')
    parser.add_argument('--hidden_size', type=int, default=config.hidden_size)
    parser.add_argument('--num_layers', type=int, default=config.num_layers)
    parser.add_argument('--dropout', type=float, default=config.dropout)
    parser.add_argument('--n_heads', type=int, default=16)
    parser.add_argument('--non_norm', type=int, default=1, help='whether to use normalize; True 0 False 1')
    parser.add_argument('--affine', type=int, default=1, help='whether to use normalize; True 1 False 0')

    # few-shot forecasting
    parser.add_argument('--percent', type=float, default=1, help='proportion of in-distribution downstream dataset')

    # PatchTST hyperparams
    parser.add_argument('--patch_len', type=int, default=2)

    # TimeMixer hyperparams
    parser.add_argument('--seq_len', type=int, default=24, help='input sequence length')
    parser.add_argument('--pred_len', type=int, default=24, help='prediction sequence length')
    parser.add_argument('--label_len', type=int, default=0, help='start token length')
    parser.add_argument('--down_sampling_window', type=int, default=2, help='down sampling window size')
    parser.add_argument('--down_sampling_layers', type=int, default=1, help='num of down sampling layers')
    parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
    parser.add_argument('--channel_independence', type=int, default=0,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--d_ff', type=int, default=256, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=3, help='window size of moving average')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--down_sampling_method', type=str, default='avg',
                        help='down sampling method, only support avg, max, conv')

    # Transformer hyperparams
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=6)

    # Crossformer
    parser.add_argument('--factor', type=int, default=3, help='attn factor')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')

    # TimeXer
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--use_norm', type=int, default=0, help='whether to use normalize; True 1 False 0')

    # TimesNet
    parser.add_argument('--c_out', type=int, default=1, help='output size')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    # GPT4TS
    parser.add_argument('--gpt_layers', type=int, default=3)
    parser.add_argument('--pretrain', type=int, default=1)
    parser.add_argument('--is_gpt', type=int, default=1)
    parser.add_argument('--freeze', type=int, default=1)
    # TimeVLM
    vlm_group = parser.add_argument_group('TimeVLM', 'Hyperparameters specific to TimeVLM')

    # --- VLM Core Parameters ---
    vlm_group.add_argument('--llm_name', type=str, default='GPT2',
                           help='Name of the Large Language Model (e.g., GPT2, LLaMA)')
    vlm_group.add_argument('--llm_dim', type=int, default=4096,
                           help='Dimension of the LLM (e.g., GPT2: 768, LLaMA-7b: 4096)')
    vlm_group.add_argument('--llm_layers', type=int, default=1, help='Number of LLM layers to use')
    vlm_group.add_argument('--finetune_vlm', type=bool, default=False, help='finetune VLM model')

    # --- Time-Series to Image Parameters ---
    vlm_group.add_argument('--image_size', type=int, default=224,
                           help='Size of the generated image (e.g., 224 for 224x224)')
    vlm_group.add_argument('--periodicity', type=int, default=24,
                           help='Main periodicity of the time series (e.g., 24 for daily patterns in hourly data)')
    vlm_group.add_argument('--three_channel_image', type=int, default=1, choices=[0, 1],
                           help='Use a 3-channel image (1 for True, 0 for False)')
    vlm_group.add_argument('--learnable_image', type=int, default=1, choices=[0, 1],
                           help='Use the learnable time-series-to-image module (1 for True, 0 for False)')

    # --- Memory Bank Parameters ---
    vlm_group.add_argument('--vlm_type', type=str, default='CLIP', help='VLM model type, e.g. CLIP, BLIP2, etc.')
    vlm_group.add_argument('--patch_memory_size', type=int, default=100, help='Size of the patch memory bank')
    vlm_group.add_argument('--top_k', type=int, default=5, help='Number of similar patches to retrieve from memory')
    vlm_group.add_argument('--use_mem_gate', type=int, default=0, choices=[0, 1],
                           help='Use the memory fusion gate (1 for True, 0 for False)')

    # --- General Architectural Parameters for TimeVLM ---
    vlm_group.add_argument('--stride', type=int, default=8, help='Stride for patch embedding')
    vlm_group.add_argument('--padding', type=int, default=8, help='padding')
    # --- TimeVLM Advanced & Ablation Parameters ---
    # --- Architectural Choices ---
    vlm_group.add_argument('--use_cross_attention', type=int, default=1, choices=[0, 1],
                           help='(1:True, 0:False) Use cross-attention to fuse multimodal features.')
    vlm_group.add_argument('--interpolation', type=str, default='bilinear',
                           help='Interpolation method for image processing (e.g., bilinear, nearest).')
    vlm_group.add_argument('--norm_const', type=float, default=0.4,
                           help='Normalization constant used in the time-series-to-image conversion.')

    # --- Ablation Study Flags (用于消融实验，即去掉模型的某个部分看效果) ---
    vlm_group.add_argument('--w_out_visual', type=int, default=0, choices=[0, 1],
                           help='(1:True, 0:False) Ablation: run WITHOUT the visual part of the model.')
    vlm_group.add_argument('--w_out_text', type=int, default=0, choices=[0, 1],
                           help='(1:True, 0:False) Ablation: run WITHOUT the text (prompt) part of the model.')
    vlm_group.add_argument('--w_out_query', type=int, default=0, choices=[0, 1],
                           help='(1:True, 0:False) Ablation: run WITHOUT the main query (temporal) part of the model.')

    # --- Debugging & Visualization ---
    vlm_group.add_argument('--save_images', type=int, default=0, choices=[0, 1],
                           help='(1:True, 0:False) Save the generated time-series images for debugging.')
    vlm_group.add_argument('--visualize_embeddings', type=int, default=0, choices=[0, 1],
                           help='(1:True, 0:False) Save embeddings for visualization (e.g., with t-SNE).')

    # --- Memory Bank Parameters (补充) ---
    vlm_group.add_argument('--memory_bank_size', type=int, default=20,
                           help='Size of the general-purpose memory bank (if used).')

    # --- TimeVLM-gpu ---
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=1, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # TimeLLM
    llm_group = parser.add_argument_group('TimeLLM', 'Hyperparameters specific to TimeLLM')
    llm_group.add_argument('--llm_model', type=str, default='LLAMA', help='LLM model')  # LLAMA, GPT2, BERT
    llm_group.add_argument('--prompt_domain', type=int, default=0, help='')
    # Scheduler args
    parser.add_argument('--loss', type=str, default=config.loss, choices=['MAE', 'MSE'])
    parser.add_argument('--lr_scheduler', type=str, default=config.lr_scheduler, choices=['cosine', 'plateau', 'none'])
    parser.add_argument('--lr_patience', type=int, default=config.lr_patience)
    parser.add_argument('--lr_factor', type=float, default=config.lr_factor)
    parser.add_argument('--eta_min', type=float, default=config.eta_min)
    parser.add_argument('--t_max', type=int, default=config.t_max)
    parser.add_argument('--early_stopping', type=int, default=5)

    # timer-xl
    parser.add_argument('--covariate', action='store_true', help='use cov', default=False)
    parser.add_argument('--flash_attention', action='store_true', help='flash attention', default=False)

    # TimeCMA
    parser.add_argument('--embedding_root', type=str, default=config.embedding_root)
    parser.add_argument('--pretrain_model_path', type=str, default='pretrain_model.pth', help='pretrain model path')

    parser.add_argument('--data_regions', nargs='+', default=['Anhui_110'])
    parser.add_argument('--ZS_data_regions', nargs='+', default=None)
    parser.add_argument('--use_time_mask', type=int, default=0, help='whether to use normalize; True 1 False 0')
    args = parser.parse_args()
    args.content = load_content(args)
    main(args)
