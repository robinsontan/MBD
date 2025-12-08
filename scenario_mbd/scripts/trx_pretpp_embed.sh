#!/bin/bash
# Script to run PreTPP/THP embedding method for transaction sequences
# Usage: Set FOLD variable or use default (0)
# Example: FOLD=1 sh scenario_mbd/scripts/trx_pretpp_embed.sh

export FOLD=${FOLD:-0}
python ptls_train_inf_down_module.py \
        fold=${FOLD} \
        --config-dir scenario_mbd/conf \
        --config-name trx_pretpp_embed
