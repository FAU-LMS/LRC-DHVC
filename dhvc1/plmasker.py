import torch
from torch import optim
import lightning as L
from lightning.pytorch.utilities import grad_norm

from plmodel import DHVCLit
from models.qmap_masker import UNetMasker
from task_loss import MaskLoss

class MaskerLit(L.LightningModule):
    def __init__(self, coder_ckpt, task="MaskRCNN", lr=1e-4, alpha=1.):
        super().__init__()
        self.save_hyperparameters()
        pl_coder = DHVCLit.load_from_checkpoint(coder_ckpt)
        self.model = pl_coder.dhvc
        self.masker = UNetMasker()
        self.task_loss = MaskLoss(task)
        self.lr = lr
        self.alpha = alpha

    def training_step(self, batch):
        T = len(batch)
        loss = 0
        qmaps = [self.masker(b) for b in batch]      
        out = self.model.forward(batch, qmaps)
        rate = out["bpp"]
        for i in range(T):
            l, task_loss_dict_update = self.get_loss(batch[i], out["x_hats"][i], rate, mode="train")
            loss = loss + l
            if i == 0:
                task_loss_dict = task_loss_dict_update
            else:
                for k, v in task_loss_dict_update.items():
                    task_loss_dict[k] += v
        
        loss = loss / T
        for k in task_loss_dict.keys():
            task_loss_dict[k] /= T
        
        task_loss_dict["train_qmap_mean"] = sum([q.mean() for q in qmaps]) / len(qmaps)
        task_loss_dict["train_qmap_std"] = sum([q.std() for q in qmaps]) / len(qmaps)
        task_loss_dict["train_psnr"] = out["psnr"]
        task_loss_dict["train_loss"] = loss.item()
        self.log_dict(task_loss_dict)
        return loss
    
    def validation_step(self, batch):
        T = len(batch)
        loss = 0
        qmaps = [self.masker(b) for b in batch]
        out = self.model.forward(batch, qmaps)
        rate = out["bpp"]
        for i, (b, x) in enumerate(zip(batch, out["x_hats"])):
            l, task_loss_dict_update = self.get_loss(b, x, rate, mode="val")
            loss = loss + l
            if i == 0:
                task_loss_dict = task_loss_dict_update
            else:
                for k, v in task_loss_dict_update.items():
                    task_loss_dict[k] += v

        loss = loss / T
        for k in task_loss_dict.keys():
            task_loss_dict[k] /= T
        task_loss_dict["val_qmap_mean"] = sum([q.mean() for q in qmaps]) / len(qmaps)
        task_loss_dict["val_qmap_std"] = sum([q.std() for q in qmaps]) / len(qmaps)
        task_loss_dict["val_psnr"] = out["psnr"]
        task_loss_dict["val_loss"] = loss.item()
        self.log_dict(task_loss_dict)
        return loss
    
    def get_loss(self, input, output, bpp, mode='train'):
        task_loss, task_loss_dict = self.task_loss(input, output, mode)
        task_loss_dict[f"{mode}_bpp"] = bpp.item()
        return self.alpha * task_loss + bpp, task_loss_dict
    
    def configure_optimizers(self):
        params = self.masker.parameters()
        opt = optim.AdamW(params, lr=self.lr)
        return opt
    
    def on_before_optimizer_step(self, optimizer):
        if False:
            norms = grad_norm(self.masker, norm_type=2)
            self.log_dict(norms)
