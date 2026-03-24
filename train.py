import numpy as np
import torch
from torch.utils.data import DataLoader
import time
import math
import logging
import argparse
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from model import ModelFramework
import config
from dataset_global import WindPowerDataset
from util import get_loss_function, calculate_metrics_global
from tqdm import tqdm
import json
from util import EarlyStopping
import numbers
import torch.nn as nn


def configure_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(config.log_dir / "train.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

def run_epoch(model, dataloader, optimizer, loss_fn, device, is_training, grad_clip_norm,args):
    model.train() if is_training else model.eval()
    total_loss = 0
    start_time = time.time()
    all_predictions = []
    all_targets = []
    all_infos = []
    data_iter = tqdm(dataloader, desc="Training" if is_training else "Evaluating", leave=False)
    with torch.set_grad_enabled(is_training):
        if args.loss == 'MSE' and args.is_poss:
            for name, module in model.named_modules():
                                  
                if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                                                
                    module.train()
        epoch_total_time = 0.0
        epoch_total_samples = 0
        for (input1, input2, targets,info) in data_iter:
            input1 = input1.to(device)
            input2 = input2.to(device)
            info = info.to(device)

            inputs = [input1,input2]
            targets = targets.to(device)
            if args.loss:
                start_time = time.time()
                predictions = model(inputs)
                end_time = time.time()
                iter_duration = end_time - start_time

                epoch_total_time += iter_duration
                epoch_total_samples += 1
                # print(f"CPU inference time: {end_time - start_time:.4f} s")
                if args.is_weighted_loss:
                    loss = loss_fn(predictions, targets, info)
                else:
                    info1=info.clone()
                    info1[info1 != 0] = 1.0
                    loss = loss_fn(predictions, targets,info1)
            else:
                (predictions,loss)= model(inputs,targets.detach().clone(),pr_lo=1,info=info,is_training=is_training)

            if args.loss=='MSE'  and args.is_poss:
                with torch.no_grad():
                    predictions_list = []
                    if is_training:
                        predictions = predictions.unsqueeze(1).repeat(1, args.sample, 1)                      
                    else:
                        for _ in range(args.sample):
                            pred = model(inputs)  # shape: (b, t)
                            predictions_list.append(pred)

                                            
                        predictions = torch.stack(predictions_list, dim=1)                      

            
            if is_training:
                if not args.forecasting_model == 'MEAN' and not args.forecasting_model == 'Naive':
                    optimizer.zero_grad()
                    loss.backward()
                    if grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                    optimizer.step()
        
            total_loss += loss.item()
                                                        
            all_predictions.append(predictions.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
            all_infos.append(info.detach().cpu().numpy())

                                   
            data_iter.set_postfix({
                'loss': f'{loss.item():.4f}',
                'speed': f'{len(input1) / (time.time() - start_time + 1e-8):.2f} samples/s'
            })
        if epoch_total_time > 0:
            avg_speed = epoch_total_time/ epoch_total_samples
            print(f"\n[Epoch Summary] Total Samples: {epoch_total_samples}, "
                  f"Total Time: {epoch_total_time:.3f}s, "
                  f"Avg Speed: {avg_speed:.4f} s")
        else:
            print("\n[Epoch Summary] No data processed.")
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_infos = np.concatenate(all_infos, axis=0)
    all_original_infos=all_infos.copy()
    all_infos[all_infos != 0] = 1.0
                             
    valid_mask = all_infos.flatten() == 1
    valid_preds = all_predictions[valid_mask]
    valid_targets = all_targets[valid_mask]

    if args.is_split_hard:
        if args.is_poss:
                                              
                                                        
            valid_original_infos = all_original_infos.flatten()[valid_mask]

            if len(valid_preds) > 0:
                                           
                num_valid = len(valid_original_infos)
                num_hard = int(0.3 * num_valid)                  

                                                        
                                              
                                                   

                if num_hard > 0:
                                                           
                                                                           
                                              
                    threshold_info = np.partition(valid_original_infos, -num_hard)[-num_hard]

                                          
                                                              
                                                                    

                                                       
                    hard_mask_prelim = valid_original_infos > threshold_info

                                     
                    num_hard_prelim = np.sum(hard_mask_prelim)

                                                   
                    tie_mask = valid_original_infos == threshold_info
                    num_remaining_hard = num_hard - num_hard_prelim

                                                
                    tie_indices = np.where(tie_mask)[0]

                                                         
                    if num_remaining_hard > 0 and len(tie_indices) > 0:
                                                                                
                        hard_indices = np.where(hard_mask_prelim)[0]
                        hard_indices = np.concatenate((hard_indices, tie_indices[:num_remaining_hard]))

                                         
                        hard_mask = np.zeros(num_valid, dtype=bool)
                        hard_mask[hard_indices] = True
                    else:
                        hard_mask = hard_mask_prelim

                    easy_mask = ~hard_mask

                else:                       
                    hard_mask = np.zeros(num_valid, dtype=bool)
                    easy_mask = np.ones(num_valid, dtype=bool)

                                          
                hard_preds = valid_preds[hard_mask]
                hard_targets = valid_targets[hard_mask]
                easy_preds = valid_preds[easy_mask]
                easy_targets = valid_targets[easy_mask]

                               
                if len(hard_preds) > 0:
                    hard_crps, hard_qice, hard_is, hard_mae, hard_mse, hard_qicp = calculate_metrics_global(hard_preds,
                                                                                                            hard_targets,
                                                                                                            args.is_poss,
                                                                                                            args.sample)
                else:
                    hard_crps = hard_qice = hard_is = hard_mae = hard_mse = hard_qicp = 0.0

                               
                if len(easy_preds) > 0:
                    easy_crps, easy_qice, easy_is, easy_mae, easy_mse, easy_qicp = calculate_metrics_global(easy_preds,
                                                                                                            easy_targets,
                                                                                                            args.is_poss,
                                                                                                            args.sample)
                else:
                    easy_crps = easy_qice = easy_is = easy_mae = easy_mse = easy_qicp = 0.0

                                      
                phase = "Train" if is_training else "Eval"
                tqdm.write(
                    f"[{phase}] Hard (30%): CRPS: {hard_crps:.4f}, QICE: {hard_qice:.4f}, IS: {hard_is:.4f}, MAE: {hard_mae:.4f}, MSE: {hard_mse:.4f}, QICP: {hard_qicp:.4f} (N={len(hard_preds)})")
                tqdm.write(
                    f"[{phase}] Easy (70%): CRPS: {easy_crps:.4f}, QICE: {easy_qice:.4f}, IS: {easy_is:.4f}, MAE: {easy_mae:.4f}, MSE: {easy_mse:.4f}, QICP: {easy_qicp:.4f} (N={len(easy_preds)})")

                                                                 

        else:                                
                                              
                                                        
            valid_original_infos = all_original_infos.flatten()[valid_mask]

            if len(valid_preds) > 0:
                                           
                num_valid = len(valid_original_infos)
                num_hard = int(0.3 * num_valid)                  

                if num_hard > 0:
                                                           
                    threshold_info = np.partition(valid_original_infos, -num_hard)[-num_hard]

                                                               
                    hard_mask_prelim = valid_original_infos > threshold_info
                    num_hard_prelim = np.sum(hard_mask_prelim)
                    tie_mask = valid_original_infos == threshold_info
                    num_remaining_hard = num_hard - num_hard_prelim

                    if num_remaining_hard > 0 and np.any(tie_mask):
                        tie_indices = np.where(tie_mask)[0]
                        hard_indices = np.where(hard_mask_prelim)[0]
                        hard_indices = np.concatenate((hard_indices, tie_indices[:num_remaining_hard]))
                        hard_mask = np.zeros(num_valid, dtype=bool)
                        hard_mask[hard_indices] = True
                    else:
                        hard_mask = hard_mask_prelim

                    easy_mask = ~hard_mask
                else:
                    hard_mask = np.zeros(num_valid, dtype=bool)
                    easy_mask = np.ones(num_valid, dtype=bool)

                                          
                hard_preds = valid_preds[hard_mask]
                hard_targets = valid_targets[hard_mask]
                easy_preds = valid_preds[easy_mask]
                easy_targets = valid_targets[easy_mask]

                               
                if len(hard_preds) > 0:
                    hard_mae, hard_mse, hard_smape, hard_r2 = calculate_metrics_global(hard_preds, hard_targets,
                                                                                       args.is_poss)
                else:
                    hard_mae = hard_mse = hard_smape = hard_r2 = 0.0

                               
                if len(easy_preds) > 0:
                    easy_mae, easy_mse, easy_smape, easy_r2 = calculate_metrics_global(easy_preds, easy_targets,
                                                                                       args.is_poss)
                else:
                    easy_mae = easy_mse = easy_smape = easy_r2 = 0.0

                                      
                phase = "Train" if is_training else "Eval"
                tqdm.write(
                    f"[{phase}] Hard (30%): MAE: {hard_mae:.4f}, MSE: {hard_mse:.4f}, SMAP: {hard_smape:.4f}, R²: {hard_r2:.4f} (N={len(hard_preds)})")
                tqdm.write(
                    f"[{phase}] Easy (70%): MAE: {easy_mae:.4f}, MSE: {easy_mse:.4f}, SMAP: {easy_smape:.4f}, R²: {easy_r2:.4f} (N={len(easy_preds)})")

                                                                 

    if args.is_poss:
                         
        if len(valid_preds) > 0:
            avg_crps, avg_qice, avg_is, avg_mae, avg_mse, avg_qicp = calculate_metrics_global(valid_preds, valid_targets, args.is_poss, args.sample)
        else:
            avg_crps = avg_qice = avg_is = 0.0
            avg_mae = avg_mse = avg_qicp = 0.0

        avg_loss = total_loss / len(dataloader)

        duration = time.time() - start_time

                   
        phase = "Train" if is_training else "Eval"
        data_iter.close()
        tqdm.write(f"[{phase}] Loss: {avg_loss:.4f}, CRPS: {avg_crps:.4f}, QICE: {avg_qice:.4f}, "
                   f"IS: {avg_is:.4f}, MAE: {avg_mae:.4f}, MSE: {avg_mse:.4f}, QICP: {avg_qicp:.4f}, Time: {duration:.2f}s")

        return avg_loss, avg_crps, avg_qice, duration, avg_is, avg_mae, avg_mse, avg_qicp
    else:
                         
        if len(valid_preds) > 0:
            avg_mae, avg_mse, avg_smape, r2 = calculate_metrics_global(valid_preds, valid_targets,args.is_poss)
        else:
            avg_mae = avg_mse = avg_smape = r2 = 0.0

        avg_loss = total_loss / len(dataloader)*100

        duration = time.time() - start_time

                   
        phase = "Train" if is_training else "Eval"
        data_iter.close()
        tqdm.write(f"[{phase}] Loss: {avg_loss:.4f}, MAE: {avg_mae:.4f}, MSE: {avg_mse:.4f}, "
                   f"SMAP: {avg_smape:.4f}, R²: {r2:.4f}, Time: {duration:.2f}s")

        return avg_loss, avg_mae, avg_mse, duration,avg_smape,r2

def main(args):
    configure_logging()
    logging.info(f"Using device: {args.device}")
    logging.info(f"Run arguments: {args}")

    # --- 1. Create Datasets and Dataloaders ---
    common_args = {
        'history_len': args.history_len,
        'pred_len': args.prediction_len,
        'climate_features': args.climate_features,
        'data_split': args.data_split,
        'station_holdout_split': args.station_holdout_split,
        'future_climate_strategy': args.future_climate_strategy,
        'future_climate_source': args.future_climate_source,
        'nwp_data_path': args.nwp_data_path,
        'nwp_forecast_interval_hours': args.nwp_forecast_interval_hours,
        'nwp_forecasts_to_use': args.nwp_forecasts_to_use,
        'cli_choose':args.cli_choose,
        'normalization': args.normalization,
        'use_time_mask': args.use_time_mask,
        'is_split_hard': args.is_split_hard,
        'args': args
    }

    train_dataset = WindPowerDataset(mode='train', **common_args)
    val_dataset = WindPowerDataset(mode='val', scalers=train_dataset.scalers, **common_args)
    test_time_dataset = WindPowerDataset(mode='test_time', scalers=train_dataset.scalers, **common_args)
    test_station_dataset = WindPowerDataset(mode='test_station', scalers=train_dataset.scalers, **common_args)

    logging.info(f"Train stations: {len(train_dataset.train_station_ids)}, Holdout stations: {len(train_dataset.holdout_station_ids)}")
    logging.info(f"Sample counts: Train={len(train_dataset)}, Val={len(val_dataset)}, Test (Time)={len(test_time_dataset)}, Test (Station)={len(test_station_dataset)}")
    if args.future_climate_source == 'NWP':
        logging.info(f"NWP mode enabled. Max possible NWP points per sample: {train_dataset.max_nwp_points}")

    use_persistent_workers = args.num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent_workers)
    test_time_loader = DataLoader(test_time_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent_workers)
    test_station_loader = DataLoader(test_station_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent_workers)

    # --- 2. Initialize Model ---
    num_climate_features = len(args.climate_features)
    if args.use_time_mask:
        num_climate_features=num_climate_features+3
    if args.history_climate_strategy == 1:
        base_feature_size = 1 + num_climate_features
    else:
        base_feature_size = 1
    
    model_constructor_args = {
        'forecasting_model': args.forecasting_model,
        'h_strategy': args.history_climate_strategy,
        'f_strategy': args.future_climate_strategy,
        'pred_len': args.prediction_len,
        'hist_len': args.history_len,
        'base_feature_size': base_feature_size,
        'num_climate_features': num_climate_features,
        'max_nwp_points': train_dataset.max_nwp_points,
        'args':args
    }

    model = ModelFramework(**model_constructor_args).to(args.device)
    if args.loss:
        loss_fn = get_loss_function(args.loss)
    else:
        loss_fn=None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    if args.lr_scheduler == 'cosine': scheduler = CosineAnnealingLR(optimizer, T_max=args.t_max, eta_min=args.eta_min)
    else: scheduler = ReduceLROnPlateau(optimizer, 'min', factor=args.lr_factor, patience=args.lr_patience)

    logging.info(f"Model initialized with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.")

    if args.is_poss:
        # --- 3. Probabilistic Training Loop ---
        best_val_crps = float('inf')

        best_epoch_results = None
        best_epoch = -1
        early_stopping = EarlyStopping(patience=args.early_stopping, verbose=True)
        for epoch in range(args.epochs):
            logging.info(f"--- Epoch {epoch + 1}/{args.epochs} ---")
            train_loss, train_crps, train_qice, train_dur, train_is, train_mae, train_mse, train_qicp = run_epoch(model,
                                                                                                                  train_loader,
                                                                                                                  optimizer,
                                                                                                                  loss_fn,
                                                                                                                  args.device,
                                                                                                                  True,
                                                                                                                  args.grad_clip_norm,
                                                                                                                  args)
            logging.info(f"Train         : Loss={train_loss:.4f}, CRPS={train_crps:.4f} ({train_dur:.2f}s)")

            val_loss, val_crps, val_qice, val_dur, val_is, val_mae, val_mse, val_qicp = run_epoch(model, val_loader,
                                                                                                  None, loss_fn,
                                                                                                  args.device,
                                                                                                  False, 0, args)
            logging.info(f"Val           : Loss={val_loss:.4f}, CRPS={val_crps:.4f} ({val_dur:.2f}s)")

            if not math.isfinite(val_crps):
                logging.error(f"[FATAL] Val CRPS is {val_crps} at epoch {epoch + 1}. Stopping training immediately.")
                break

            if len(test_time_loader) > 0:
                test_loss, test_crps1, test_qice1, test_dur, test_is1, test_mae1, test_mse1, test_qicp1 = run_epoch(
                    model, test_time_loader, None,
                    loss_fn, args.device, False, 0,
                    args)
                logging.info(f"Test (Time)   : Loss={test_loss:.4f}, CRPS={test_crps1:.4f} ({test_dur:.2f}s)")
            else:
                test_crps1 = 0
                test_qice1 = 0
                test_is1 = 0
                test_mae1 = 0
                test_mse1 = 0
                test_qicp1 = 0

            if len(test_station_loader) > 0:
                test_loss, test_crps2, test_qice2, test_dur, test_is2, test_mae2, test_mse2, test_qicp2 = run_epoch(
                    model, test_station_loader, None,
                    loss_fn, args.device, False, 0,
                    args)
                logging.info(f"Test (Station): Loss={test_loss:.4f}, CRPS={test_crps2:.4f} ({test_dur:.2f}s)")
            else:
                test_crps2 = 0
                test_qice2 = 0
                test_is2 = 0
                test_mae2 = 0
                test_mse2 = 0
                test_qicp2 = 0

            early_stopping(val_crps, model)               
            if val_crps < best_val_crps:                  
                best_val_crps = val_crps
                best_epoch = epoch
                best_epoch_results = {
                    'epoch': epoch + 1,
                    'train_crps': train_crps,
                    'train_qice': train_qice,
                    'train_is': train_is,
                    'train_mae': train_mae,
                    'train_mse': train_mse,
                    'train_qicp': train_qicp,
                    'val_crps': val_crps,
                    'val_qice': val_qice,
                    'val_is': val_is,
                    'val_mae': val_mae,
                    'val_mse': val_mse,
                    'val_qicp': val_qicp,
                    'test_time_crps': test_crps1,
                    'test_time_qice': test_qice1,
                    'test_time_is': test_is1,
                    'test_time_mae': test_mae1,
                    'test_time_mse': test_mse1,
                    'test_time_qicp': test_qicp1,
                    'test_station_crps': test_crps2,
                    'test_station_qice': test_qice2,
                    'test_station_is': test_is2,
                    'test_station_mae': test_mae2,
                    'test_station_mse': test_mse2,
                    'test_station_qicp': test_qicp2,
                }
                torch.save(model.state_dict(), config.checkpoint_dir / "best_model.pth")
                logging.info(f"Validation loss improved. Model saved.")

            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_crps)              
            else:
                scheduler.step()


            if early_stopping.early_stop:
                logging.info(f"Early stopping triggered after {epoch + 1} epochs.")
                break

        if best_epoch_results is not None:
            metrics = {k: f"{v:.4f}" if isinstance(v, numbers.Number) else v for k, v in best_epoch_results.items()}
            args_str = json.dumps(vars(args), separators=(',', ':'))

            line = (
                f"train_crps:{metrics['train_crps']},train_qice:{metrics['train_qice']},train_is:{metrics['train_is']},"
                f"train_mae:{metrics['train_mae']},train_mse:{metrics['train_mse']},train_qicp:{metrics['train_qicp']},"
                f"val_crps:{metrics['val_crps']},val_qice:{metrics['val_qice']},val_is:{metrics['val_is']},"
                f"val_mae:{metrics['val_mae']},val_mse:{metrics['val_mse']},val_qicp:{metrics['val_qicp']},"
                f"test_time_crps:{metrics['test_time_crps']},test_time_qice:{metrics['test_time_qice']},test_time_is:{metrics['test_time_is']},"
                f"test_time_mae:{metrics['test_time_mae']},test_time_mse:{metrics['test_time_mse']},test_time_qicp:{metrics['test_time_qicp']},"
                f"test_station_crps:{metrics['test_station_crps']},test_station_qice:{metrics['test_station_qice']},test_station_is:{metrics['test_station_is']},"
                f"test_station_mae:{metrics['test_station_mae']},test_station_mse:{metrics['test_station_mse']},test_station_qicp:{metrics['test_station_qicp']},"
                f"args:{args_str}"
            )

            if args.task is not None:
                result_dir = config.benchmark_root / "results" / f"{args.task}" / f"{args.future_climate_strategy}" / f"{args.forecasting_model}" / f"{args.future_climate_source}"
            else:
                result_dir = config.benchmark_root / "results" / f"{args.forecasting_model}"
            result_dir.mkdir(parents=True, exist_ok=True)
            result_file = result_dir / f"pred_len{args.prediction_len}.txt"

            with open(result_file, 'a', encoding='utf-8') as f:
                f.write(line.strip() + '\n')

            logging.info(f"Best result saved: {result_file}")
    else:

        # --- 3. Training Loop ---
        best_val_loss = float('inf')


        best_val_mse = float('inf')
        best_epoch_results = None
        best_epoch = -1
        early_stopping = EarlyStopping(patience=args.early_stopping, verbose=True)


        for epoch in range(args.epochs):
            logging.info(f"--- Epoch {epoch + 1}/{args.epochs} ---")
            train_loss, train_mae, train_mse, train_dur,train_smape,train_r2 = run_epoch(model, train_loader, optimizer, loss_fn, args.device, True, args.grad_clip_norm, args)
            logging.info(f"Train         : Loss={train_loss:.4f}, MAE={train_mae:.4f} ({train_dur:.2f}s)")

            val_loss, val_mae, val_mse, val_dur,val_smape,val_r2 = run_epoch(model, val_loader, None, loss_fn, args.device, False, 0, args)
            logging.info(f"Val           : Loss={val_loss:.4f}, MAE={val_mae:.4f} ({val_dur:.2f}s)")

            if len(test_time_loader) > 0:
                test_loss, test_mae1, test_mse1, test_dur ,test_smape1,test_r21 = run_epoch(model, test_time_loader, None, loss_fn, args.device, False, 0, args)
                logging.info(f"Test (Time)   : Loss={test_loss:.4f}, MAE={test_mae1:.4f} ({test_dur:.2f}s)")
            else:
                test_mae1=0
                test_mse1=0
                test_smape1=0
                test_r21=1

            if len(test_station_loader) > 0:
                test_loss, test_mae2, test_mse2, test_dur ,test_smape2,test_r22 = run_epoch(model, test_station_loader, None, loss_fn, args.device, False, 0, args)
                logging.info(f"Test (Station): Loss={test_loss:.4f}, MAE={test_mae2:.4f} ({test_dur:.2f}s)")
            else:
                test_mae2=0
                test_mse2=0
                test_smape2=0
                test_r22=1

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
                    'test_time_mae': test_mae1,
                    'test_time_mse': test_mse1,
                    'test_time_smape': test_smape1,
                    'test_time_r2': test_r21,
                    'test_station_mae': test_mae2,
                    'test_station_mse': test_mse2,
                    'test_station_smape': test_smape2,
                    'test_station_r2': test_r22,
                }

            if isinstance(scheduler, ReduceLROnPlateau): scheduler.step(val_mse)
            else: scheduler.step()

            if val_mse < best_val_loss:
                best_val_loss = val_mse
                torch.save(model.state_dict(), config.checkpoint_dir / "best_model.pth")
                logging.info(f"Validation loss improved. Model saved.")

            if early_stopping.early_stop:
                logging.info(f"Early stopping triggered after {epoch + 1} epochs.")
                break

        if best_epoch_results is not None:
            metrics = {k: f"{v:.4f}" if isinstance(v, numbers.Number) else v for k, v in best_epoch_results.items()}

                                        
            args_str = json.dumps(vars(args), separators=(',', ':'))

                    
            line = (
                f"train_mae:{metrics['train_mae']},train_mse:{metrics['train_mse']},train_smape:{metrics['train_smape']},train_r2:{metrics['train_r2']},"
                f"val_mae:{metrics['val_mae']},val_mse:{metrics['val_mse']},val_smape:{metrics['val_smape']},val_r2:{metrics['val_r2']},"
                f"test_time_mae:{metrics['test_time_mae']},test_time_mse:{metrics['test_time_mse']},test_time_smape:{metrics['test_time_smape']},test_time_r2:{metrics['test_time_r2']},"
                f"test_station_mae:{metrics['test_station_mae']},test_station_mse:{metrics['test_station_mse']},test_station_smape:{metrics['test_station_smape']},test_station_r2:{metrics['test_station_r2']},"
                f"args:{args_str}"
            )

                             
            if args.task is not None:
                result_dir = config.benchmark_root / "results" / f"{args.task}"/f"{args.future_climate_strategy}"/f"{args.forecasting_model}"/f"{args.future_climate_source}"
            else:
                result_dir = config.benchmark_root / "results"/f"{args.forecasting_model}"
            result_dir.mkdir(parents=True, exist_ok=True)
            result_file = result_dir /f"pred_len{args.prediction_len}.txt"

            with open(result_file, 'a', encoding='utf-8') as f:
                f.write(line.strip() + '\n')           

            logging.info(f"Best result saved: {result_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train LSTM for Wind Power Forecasting")
    # General args
    parser.add_argument('--device', type=str, default='cuda:2')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--learning_rate', type=float, default=config.learning_rate)
    parser.add_argument('--grad_clip_norm', type=float, default=-1.0)
    parser.add_argument('--task', type=str, default=None)
    parser.add_argument('--is_poss', type=int, default=0)
    parser.add_argument('--sample', type=int, default=5)
    parser.add_argument('--is_split_hard', type=int, default=0)
    parser.add_argument('--is_weighted_loss', type=int, default=0)

    # Data args
    parser.add_argument('--cut_hist_len', type=int, default=-1)
    parser.add_argument('--history_len', type=int, default=24)
    parser.add_argument('--prediction_len', type=int, default=6)
    parser.add_argument('--climate_features', nargs='+', default=config.climate_features)
    parser.add_argument('--data_regions', nargs='+', default=['D1'])
    parser.add_argument('--ZS_data_regions', nargs='+', default=None)
    parser.add_argument('--data_split', type=float, nargs=3, default=[0.8,0.2,0])
    parser.add_argument('--station_holdout_split', type=float, default=config.station_holdout_split)
    parser.add_argument('--cli_choose', type=str, default='bilinear')
    parser.add_argument('--num_workers', type=int, default=config.num_workers)
    parser.add_argument('--normalization', type=str, default='min_max',choices=['min_max','standardization'])
    parser.add_argument('--use_time_mask', type=int, default=0, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--tasm', type=int, default=0, help='train stations_id mask')
    parser.add_argument('--tesm', type=int, default=0, help='test stations_id mask')

    # Model strategy args
    parser.add_argument('--history_climate_strategy', type=int, default=1, choices=[1,0])
    parser.add_argument('--future_climate_strategy', type=str, default='feature_concat', choices=['none', 'time_concat', 'feature_concat'])
    parser.add_argument('--future_climate_source', type=str, default='NWP', choices=['ERA5', 'NWP'])
    parser.add_argument('--nwp_data_path', type=str, default=config.nwp_data_path)
    parser.add_argument('--nwp_forecast_interval_hours', type=int, default=config.nwp_forecast_interval_hours)
    parser.add_argument('--nwp_forecasts_to_use', type=int, default=1)

    # Model hyperparams
    parser.add_argument('--forecasting_model', type=str, default='TimesNet')
    parser.add_argument('--hidden_size', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=config.dropout)
    parser.add_argument('--n_heads', type=int, default=16)
    parser.add_argument('--non_norm', type=int, default=1, help='whether to use normalize; True 0 False 1')
    parser.add_argument('--affine', type=int, default=1, help='whether to use normalize; True 1 False 0')
    # PatchTST hyperparams
    parser.add_argument('--patch_len', type=int, default=16)

    # TimeMixer hyperparams
    parser.add_argument('--seq_len', type=int, default=6, help='input sequence length')
    parser.add_argument('--pred_len', type=int, default=6, help='prediction sequence length')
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

    #Transformer hyperparams
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=6)

    #TimeXer
    parser.add_argument('--features', type=str, default='MS',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--use_norm', type=int, default=0, help='whether to use normalize; True 1 False 0')

    #TMDM
    parser.add_argument('--num_timesteps', type=int, default=1000)
    parser.add_argument('--k_z', type=float, default=0.01)
    parser.add_argument('--k_cond', type=float, default=1, help='Condition weight')
    parser.add_argument('--factor', type=float, default=3)
    parser.add_argument('--output_attention', type=int, default=0)
    parser.add_argument('--label_len', type=int, default=6)

    #CSDI
    parser.add_argument('--timeemb', type=int, default=128)
    parser.add_argument('--featureemb', type=int, default=16)

    # Scheduler args
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--lr_scheduler', type=str, default=config.lr_scheduler, choices=['cosine', 'plateau', 'none'])
    parser.add_argument('--lr_patience', type=int, default=config.lr_patience)
    parser.add_argument('--lr_factor', type=float, default=config.lr_factor)
    parser.add_argument('--eta_min', type=float, default=config.eta_min)
    parser.add_argument('--t_max', type=int, default=config.t_max)
    parser.add_argument('--early_stopping', type=int, default=5)
    args = parser.parse_args()
    if args.loss=="NONE":
        args.loss=None
    args.d_model=args.hidden_size
    args.seq_len=args.history_len
    args.pred_len=args.prediction_len
    args.d_ff=args.d_model*2
    main(args)
