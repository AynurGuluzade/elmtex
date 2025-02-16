#!/bin/bash
#SBATCH --job-name=run_llm
#SBATCH --output=output.out
#SBATCH --error=error.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:2
#SBATCH --ntasks=1
#SBATCH --time=48:00:00

# export Huggingface token for downloading private models (or models requiring access e.g., llama 3)
export HF_TOKEN=xxx

# Main variables
model="meta-llama/Llama-3.1-8B-Instruct"
served_model_name="Llama-3.1-8B-Instruct"
download_dir="/models/vllm"
port=4551

echo "Model: $model"
echo "Served model name for api calls: $served_model_name"
echo "Download directory for model: $download_dir"
echo "Hostname: $(hostname -I | grep -o '\b10\.[0-9]\+\.[0-9]\+\.[0-9]\+\b' | head -n 1)"
echo "Port: $port"
echo "Running model..."

vllm serve $model \
--served-model-name $served_model_name \
--host "0.0.0.0" \
--port $port \
--max-model-len 16384 \
--tensor-parallel-size 2 \
--gpu-memory-utilization 0.95 \
--download-dir $download_dir