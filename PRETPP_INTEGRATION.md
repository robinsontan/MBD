# PreTPP/EasyTPP Integration for MBD

## Overview

This integration implements Scheme C (high-intrusion) integration of Temporal Point Process (TPP) models into the MBD framework using EasyTPP library. The implementation uses the Transformer Hawkes Process (THP) model for learning event sequence representations.

## Components

### 1. Dependencies (`requirements.txt`)
- Added `easy-tpp @ git+https://github.com/ant-research/EasyTemporalPointProcess.git@main`
- EasyTPP provides state-of-the-art TPP models including THP (Transformer Hawkes Process)

### 2. Wrapper Module (`modules/pretpp_wrapper.py`)

The `PreTPPWrapper` class is a PyTorch Lightning module that:

- **Inherits from**: `pl.LightningModule` (compatible with MBD training pipeline)
- **Wraps**: EasyTPP's THP (Transformer Hawkes Process) model
- **Handles batch mapping**: Converts MBD's `PaddedBatch` format to TPP expected format
  - `trx_event_time` → `timestamps` (with configurable scaling)
  - `event_type` → `types` (categorical event identifiers)
- **Preserves masking**: Maintains `seq_lens` information from PaddedBatch
- **Implements loss**: MTPP/TPP negative log-likelihood loss
- **Configures training**: AdamW optimizer with StepLR or CosineAnnealingLR scheduler

Key methods:
- `_prepare_batch()`: Converts MBD batch to TPP format with proper masking
- `forward()`: Extracts embeddings from last valid position
- `_compute_loss()`: Computes TPP log-likelihood loss
- `training_step()` / `validation_step()`: Standard PyTorch Lightning training hooks
- `configure_optimizers()`: Sets up optimizer and scheduler

### 3. Training Configuration (`scenario_mbd/conf/trx_pretpp_embed.yaml`)

Main configuration file that orchestrates:
- Dataset loading via `parquet_pretpp_trx`
- Model hyperparameters (num_types, d_model, n_heads, n_layers, etc.)
- Training settings (batch sizes, learning rate, scheduler)
- Inference configuration
- Downstream task configuration

Key hyperparameters:
```yaml
num_types: 58          # Number of event types
time_scale: 0.000001   # Timestamp normalization factor
d_model: 128           # Hidden dimension
n_heads: 4             # Attention heads
n_layers: 4            # Transformer layers
dropout: 0.1           # Dropout rate
lr: 0.001              # Learning rate
```

### 4. Dataset Configuration (`scenario_mbd/conf/dataset_unsupervised/parquet_pretpp_trx.yaml`)

Specifies data loading and preprocessing:
- Loads transaction data from parquet files
- Filters: DeleteNan, SeqLenFilter, ISeqLenLimit (max 1024)
- Category clipping for event types
- Train/validation split by fold

### 5. Inference Configuration (`scenario_mbd/conf/inference/inference_pretpp_embed.yaml`)

Configures inference pipeline:
- Keeps essential fields: `client_id`, `trx_event_time`, `event_type`, `target_*`
- Outputs embeddings to `scenario_mbd/data/${embed_file_name}/`
- Preserves `client_id` and targets for downstream compatibility
- Uses `GetSplit` filter for monthly splits

### 6. Execution Script (`scenario_mbd/scripts/trx_pretpp_embed.sh`)

Bash script for easy execution following MBD conventions:
```bash
#!/bin/bash
# Usage: Set FOLD variable or use default (0)
export FOLD=${FOLD:-0}
python ptls_train_inf_down_module.py \
    fold=${FOLD} \
    --config-dir scenario_mbd/conf \
    --config-name trx_pretpp_embed
```

Run with:
```bash
# Use default fold (0)
sh scenario_mbd/scripts/trx_pretpp_embed.sh

# Or specify a fold
FOLD=2 sh scenario_mbd/scripts/trx_pretpp_embed.sh
```

## Usage

### Basic Training

```bash
python ptls_train_inf_down_module.py \
    --config-path scenario_mbd/conf \
    --config-name trx_pretpp_embed \
    fold=0 \
    trainer.gpus=1
```

### Using the Shell Script

```bash
sh scenario_mbd/scripts/trx_pretpp_embed.sh
```

### Hyperparameter Tuning

Override parameters via command line:

```bash
python ptls_train_inf_down_module.py \
    --config-path scenario_mbd/conf \
    --config-name trx_pretpp_embed \
    fold=0 \
    pl_module.d_model=256 \
    pl_module.n_layers=6 \
    pl_module.lr=0.0005 \
    data_module.train_batch_size=64
```

## Output

### Training
- Model weights: `scenario_mbd/models/trx_pretpp_embed_{fold}.p`
- TensorBoard logs: `lightning_logs/trx_pretpp_embed_{fold}/`

### Inference
- Embeddings: `scenario_mbd/data/trx_pretpp_embed_{fold}/train.parquet` and `test.parquet`
- Format: Parquet files with columns:
  - `client_id`: Client identifier
  - `emb_0000` to `emb_{d_model-1}`: Embedding dimensions
  - `target_1` to `target_4`: Target labels

### Downstream
- Results: CSV files with AUROC scores (via downstream configuration)

## Downstream Compatibility

The generated embeddings are fully compatible with:
- Late fusion approaches (concatenation, blending)
- Multimodal matching tasks
- All existing downstream models (LightGBM, XGBoost, etc.)

## Architecture Details

### Transformer Hawkes Process (THP)

The THP model learns temporal event representations by:
1. Embedding event types
2. Encoding temporal positions
3. Multi-head self-attention over event sequences
4. Hawkes process intensity function for likelihood computation

### Batch Mapping

The wrapper handles the conversion:
1. Extract `trx_event_time` and `event_type` from PaddedBatch
2. Scale timestamps to reasonable range
3. Compute time deltas between consecutive events
4. Create attention masks (causal + padding)
5. Extract seq_lens for proper masking

### Loss Computation

The TPP loss is the negative log-likelihood:
- Event likelihood: Probability of observed event types at observed times
- Non-event likelihood: Survival probability between events
- Integrated using Monte Carlo sampling

## Testing

Run the integration test:
```bash
python test_pretpp_integration.py
```

This validates:
- YAML configuration syntax
- Python module syntax
- Module imports (if dependencies available)
- Configuration field mappings

## Requirements for Full Testing

To run full training/inference:
1. Install dependencies: `pip install -r requirements.txt`
2. Download MBD dataset
3. Preprocess data (see `notebooks/Preprocessing`)
4. Run training script

## Notes

- **Time scaling**: The `time_scale` parameter (default: 1e-6) normalizes Unix timestamps to a reasonable range for the neural network
- **Max sequence length**: Limited to 1024 for memory efficiency (can be adjusted)
- **GPU memory**: Requires ~8GB GPU memory with default settings
- **Training time**: ~2-4 hours per fold on a single GPU

## References

- EasyTPP: https://github.com/ant-research/EasyTemporalPointProcess
- THP Paper: "Transformer Hawkes Process" (ICML 2020)
- MBD Dataset: Multimodal Banking Dataset
