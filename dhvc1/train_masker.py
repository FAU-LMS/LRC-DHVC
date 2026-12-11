import sys, yaml, os
import argparse

import torch
import lightning as L
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger

from plmasker import MaskerLit
from data import CITYSCAPESDataModule

def train(config):
    torch.set_float32_matmul_precision("high")
    logger = TensorBoardLogger(save_dir=config["training"]["save_dir"], version=config["training"]["version_name"], name="lightning_logs")
    trainer = L.Trainer(max_epochs=config["training"]["epochs"], log_every_n_steps=25, callbacks=TQDMProgressBar(refresh_rate=25), logger=logger)
    if config["training"]["ckpt"]:
        model = MaskerLit.load_from_checkpoint(config["training"]["ckpt"], coder_ckpt=config["training"]["coder"], task=config["training"]["task"], lr=config["training"]["lr"], alpha=config["training"]["alpha"])
    else:
        model = MaskerLit(coder_ckpt=config["training"]["coder"], task=config["training"]["task"], lr=config["training"]["lr"], alpha=config["training"]["alpha"])
    if config["dataset"]["name"] == "CITYSCAPES":
        dm = CITYSCAPESDataModule(batch_size=config["training"]["batch_size"], patch_size=config["dataset"]["patch_size"], max_frames=config["dataset"]["max_frames"], format="rgb")
    trainer.fit(model, datamodule=dm, ckpt_path=config["training"]["ckpt"] if config["training"]["resume"] else None)

def parse_args(argv):
    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to config file.")
    parser.add_argument("-d", "--dataset", type=str, required=True, help="Dataset name.")
    return parser.parse_args(argv)

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["dataset"]["name"] = args.dataset
    train(config)
