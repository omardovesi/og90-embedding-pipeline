#!/bin/bash
#SBATCH --job-name=og90_embed
#SBATCH --partition=gpu
#SBATCH --qos=long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=14-00:00:00
#SBATCH --output=/work/pi_yingzhang_uri_edu/omar_dovesi_uri_edu/og90/logs/embed_%j.out
#SBATCH --error=/work/pi_yingzhang_uri_edu/omar_dovesi_uri_edu/og90/logs/embed_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=omar_dovesi@uri.edu

module load python/3.12.3
module load cuda/12.6

# Install dependencies
pip install torch transformers httpx httpcore typing_extensions importlib_metadata qdrant-client==1.9.0 datasets einops biopython tqdm --break-system-packages --quiet

# Start Qdrant server with config file
/home/omar_dovesi_uri_edu/qdrant --config-path /home/omar_dovesi_uri_edu/qdrant_config/config.yaml &
QDRANT_PID=$!
echo "Qdrant server started with PID $QDRANT_PID"

# Wait for Qdrant to be ready
echo "Waiting for Qdrant to start..."
sleep 15

# Verify Qdrant is running
curl -s http://localhost:6333/healthz && echo "Qdrant is healthy" || echo "Qdrant failed to start"

# Run embedding script
python /home/omar_dovesi_uri_edu/embed_og90.py

# Cleanup
kill $QDRANT_PID
