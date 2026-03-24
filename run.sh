#!/bin/bash

# This script runs a hyperparameter search for wind power forecasting training.

# --- parameter options ---
history_climate_strategys=(0 1)
future_climate_strategies=("feature_concat" "none" "time_concat")
#future_climate_strategies=("feature_concat" "time_concat")
future_climate_sources=("NWP" "ERA5")
history_prediction_lengths=(
    "336 168"
    "24 6"
    "72 24"
)
hidden_sizes=(128)
num_layers_list=(3)
batch_sizes=(1024)
learning_rates=(0.001)

# fixed parameters
data_regions="D1"
station_holdout_split=0
data_split="0.7 0.1 0.2"
climate_features="u100 v100 t2m d2m sp ssrd"
dropout=0.2
epochs=50
scheduler="cosine"
lr_patience=3
lr_factor=0.1
eta_min=1e-7
t_max=15
forecasting_model="Crossformer"

task="task_Multi-scale_D1"
#percent=1
# GPU setup
gpus=("cuda:6")
num_gpus=${#gpus[@]}
gpu_semaphore() {
    local gpu_id=$1
    local sem_file="/tmp/gpu_semaphore.$gpu_id"
    touch "$sem_file"
    echo "Waiting for GPU $gpu_id..."
    while [ $(jobs -r | wc -l) -ge $num_gpus ]; do
        sleep 1
    done
}

# script directory
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
#project_root=$(dirname "$(dirname "$script_dir")")
#LOG_DIR="$project_root/logs/Crossformer"

#mkdir -p "$LOG_DIR"
#echo "All job logs will be dynamically saved to: $LOG_DIR"
# counter
job_count=0

# --- hyperparameter search loop ---
for history_climate_strategy in "${history_climate_strategys[@]}"; do
if [ "$history_climate_strategy" -eq 0 ]; then
    future_climate_strategies=("none")
else
    future_climate_strategies=("feature_concat" "none" "time_concat")
fi
for future_climate_strategy in "${future_climate_strategies[@]}"; do
     if [[ "$future_climate_strategy" == "none" ]]; then
    future_climate_sources=("ERA5")
else
    future_climate_sources=("NWP" "ERA5")
fi
   for future_climate_source in "${future_climate_sources[@]}"; do
    for hp_len in "${history_prediction_lengths[@]}"; do
        read history_len prediction_len <<< "$hp_len"


        case "$prediction_len" in
            6)
                patch_len=2
                ;;
            24)
                patch_len=8
                ;;
            *)
                patch_len=48
                ;;
        esac

        for hidden_size in "${hidden_sizes[@]}"; do
            for num_layers in "${num_layers_list[@]}"; do
                for batch_size in "${batch_sizes[@]}"; do
                    for learning_rate in "${learning_rates[@]}"; do
                       # LOG_FILE="$LOG_DIR/${forecasting_model}_${future_climate_strategy}_${future_climate_source}_H${history_len}P${prediction_len}_D${d_model}_LR${learning_rate}.log"
                          if [[ "$future_climate_source" == "NWP" ]] && \
   [[ "$future_climate_strategy" == "feature_concat" || "$future_climate_strategy" == "time_concat" ]]; then
    nwp_forecasts_to_uses=(1 3 5)
else
    nwp_forecasts_to_uses=(1)
fi
  for nwp_forecasts_to_use in "${nwp_forecasts_to_uses[@]}"; do
                            for i in 1 2 3; do
                        # Select GPU in round-robin fashion
                        gpu_id=$(( job_count % num_gpus ))
                        device="${gpus[$gpu_id]}"

                        echo "Launching job $((job_count + 1)): $future_climate_strategy, $future_climate_source, H$history_len P$prediction_len, hs$hidden_size, nl$num_layers, bs$batch_size, lr$learning_rate on $device"

                        # Launch training in background
                        python "$script_dir/train.py" \
                            --future_climate_strategy "$future_climate_strategy" \
                            --data_split $data_split \
                            --station_holdout_split "$station_holdout_split" \
                            --history_len "$history_len" \
                            --prediction_len "$prediction_len" \
                            --climate_features $climate_features \
                            --future_climate_source "$future_climate_source" \
                            --hidden_size "$hidden_size" \
                            --num_layers "$num_layers" \
                            --dropout "$dropout" \
                            --epochs "$epochs" \
                            --forecasting_model $forecasting_model\
                            --history_climate_strategy "$history_climate_strategy" \
                            --batch_size "$batch_size" \
                            --task "$task" \
                            --data_regions $data_regions\
                            --patch_len "$patch_len"\
                            --learning_rate "$learning_rate" \
                            --lr_scheduler "$scheduler" \
                            --eta_min "$eta_min" \
                            --t_max "$t_max" \
                            --lr_patience "$lr_patience" \
                            --lr_factor "$lr_factor" \
                            --device "$device" \
                            --nwp_forecasts_to_use "$nwp_forecasts_to_use"    &
                            #--percent "$percent" \
                            #> "$LOG_FILE" 2>&1 &

                        # Optional: limit concurrent background jobs to 8
                        if (( (job_count + 1) % num_gpus == 0 )); then
                            echo "Waiting for the current batch of jobs to finish..."
                            wait
                        fi
                        ((job_count++))
                    done
                    done
                    done
                done
                done
            done
        done
    done
done
done
# Wait for all jobs to complete
echo "All jobs launched. Waiting for completion..."
wait

echo "Hyperparameter search completed. Total jobs: $job_count"