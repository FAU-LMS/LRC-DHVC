import sys, yaml, os
import argparse

import torch
import lightning as L
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger

from plmodel import DHVCLit
from data import VIMEO90kDataModule, VIMEO32DataModule, CITYSCAPESDataModule, BVIAOMDataModule

def train(config):
    torch.set_float32_matmul_precision("high")
    #grad_accu = config["training"]["virtual_batch_size"]//config["training"]["batch_size"]
    logger = TensorBoardLogger(save_dir=config["training"]["save_dir"], version=config["training"]["version_name"], name="lightning_logs")
    trainer = L.Trainer(max_epochs=config["training"]["epochs"], log_every_n_steps=25, callbacks=TQDMProgressBar(refresh_rate=25), logger=logger)
    if config["training"]["ckpt"]:
        model = DHVCLit.load_from_checkpoint(config["training"]["ckpt"], stage=config["training"]["stage"], loss_dict=config["training"]["loss"], qmap_config=config["training"]["qmap_config"], lr=config["training"]["lr"])
    else:
        model = DHVCLit(stage=config["training"]["stage"], sft=config["training"]["sft"], loss_dict=config["training"]["loss"], qmap_config=config["training"]["qmap_config"], lr=config["training"]["lr"])
    if config["training"]["reset_avg"]:
        model.avg_loss.reset()
    if config["dataset"]["name"] == "VIMEO90k":
        dm = VIMEO90kDataModule(batch_size=config["training"]["batch_size"], patch_size=config["dataset"]["patch_size"], max_frames=config["dataset"]["max_frames"], format="rgb")
    elif config["dataset"]["name"] == "VIMEO32":
        dm = VIMEO32DataModule(batch_size=config["training"]["batch_size"], patch_size=config["dataset"]["patch_size"], max_frames=config["dataset"]["max_frames"], format="rgb")
    elif config["dataset"]["name"] == "CITYSCAPES":
        dm = CITYSCAPESDataModule(batch_size=config["training"]["batch_size"], patch_size=config["dataset"]["patch_size"], max_frames=config["dataset"]["max_frames"], format="rgb")
    elif config["dataset"]["name"] == "BVIAOM":
        dm = BVIAOMDataModule(batch_size=config["training"]["batch_size"], patch_size=config["dataset"]["patch_size"], max_frames=config["dataset"]["max_frames"], format="rgb")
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