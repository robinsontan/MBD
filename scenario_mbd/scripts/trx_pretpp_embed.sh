export FOLD=0
python ptls_train_inf_down_module.py \
        fold=${FOLD} \
        "dataset_unsupervised.train.data_files.${FOLD}='scenario_mbd/data/trx/fold=5'"\
        "inference.dataset_train.data_files.${FOLD}='scenario_mbd/data/trx/fold=5'" \
            --config-dir scenario_mbd/conf --config-name trx_pretpp_embed
