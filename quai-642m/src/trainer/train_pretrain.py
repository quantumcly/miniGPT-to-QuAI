"""Raw-text pretraining entry: python -m trainer.train_pretrain --help.

Legacy code is preserved in the old checkout and this run's backup. Prepare
immutable input caches with scripts.prepare_pretrain_run before training.
"""
from trainer.pretrain_engine import main

if __name__ == "__main__":
    main()
