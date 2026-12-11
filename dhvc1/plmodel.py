import random

import torch
import torch.nn.functional as F
from torch import optim
import torchvision
import lightning as L

from models.dhvc import dhvc_base
from qmap_generator import QMapGenerator

class DHVCLit(L.LightningModule):
    def __init__(self, stage=0, sft=False, loss_dict=False, qmap_config=None, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.dhvc = dhvc_base(sft=sft, loss_dict=loss_dict, blur_strength=qmap_config["blur_strength"] if qmap_config is not None else 0.0)
        self.lr = lr
        self.stage = stage
        self.avg_loss = MovingAverageMeter()
        self.qmap_gen = QMapGenerator(qmap_config) if qmap_config is not None else None

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        opt.zero_grad()
        if self.qmap_gen is not None and self.stage:
            qmaps = self.qmap_gen.generate(batch)
        else:
            qmaps = self._gen_qmaps(batch)
        out = self.dhvc(batch, qmaps)
        log_dict = {
            "train_bpp": out['bpp'],
            "train_psnr": out['psnr'],
            "train_loss": out['loss'].item(),
        }
        loss = out['loss']
        #if not loss.isnan().any() and not loss.isinf().any() and loss < 20*self.avg_loss.avg:
        self.manual_backward(loss)
        self.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        self.avg_loss.update(loss.item())
        #else:
        #    torchvision.utils.save_image(batch[0], f"error_batch_{out['max_loss_idx']}.png")
        opt.step()
        self.log_dict(log_dict)
        
    def validation_step(self, batch, batch_idx):
        if self.qmap_gen is not None and self.stage:
            qmaps = self.qmap_gen.generate(batch)
        else:
            qmaps = self._gen_qmaps(batch)
        out = self.dhvc(batch, qmaps)
        log_dict = {
            "val_bpp": out['bpp'],
            "val_psnr": out['psnr'],
            "val_loss": out['loss'].item(),
        }
        self.log_dict(log_dict)
        
    def _gen_qmaps(self, batch):
        T = len(batch)
        shape = batch[0].shape
        dtype = batch[0].dtype
        device = batch[0].device
        qmaps = []
        for i in range(T):
            empty = torch.empty((shape[0], 1, *shape[2:]), dtype=dtype, device=device, requires_grad=False)
            if self.stage == 0:
                empty = torch.ones_like(empty)
                qmaps.append(empty)
            elif i == 0:
                for b in range(shape[0]):
                    rand_num = random.random()
                    if rand_num < 0.7:
                        empty[b] = torch.ones_like(empty[b]) * random.uniform(0., 1.)
                    elif rand_num < 0.85:
                        start = random.random()
                        end = random.random()
                        empty[b] = torch.linspace(start, end, steps=shape[3], device=empty.device, dtype=empty.dtype).repeat(1, 1, shape[2], 1)
                    else:
                        start = random.random()
                        end = random.random()
                        empty[b] = torch.unsqueeze(torch.linspace(start, end, steps=shape[2], device=empty.device, dtype=empty.dtype), dim=-1).repeat(1, 1, 1, shape[3])
                    qmaps.append(empty)
            else:
                prev_qmap = qmaps[-1]
                qmap = prev_qmap# + 0.1 * torch.randn_like(empty)
                qmaps.append(qmap)
        return qmaps
    
    def configure_optimizers(self):
        params = self.dhvc.parameters()
        opt = optim.AdamW(params, lr=self.lr)
        return opt
    
    def on_train_start(self):
        print("Loss values:")
        print(f"Alpha: {self.dhvc.alpha}")
        print(f"Beta: {self.dhvc.beta}")
        print(f"Gamma: {self.dhvc.gamma}")
    
class MovingAverageMeter:
    def __init__(self, len=100):
        self.reset()
        self.len = len

    def reset(self):
        self.list = []
        self.avg = float('inf')

    def update(self, val):
        if len(self.list) >= self.len:
            self.list.pop(0)
        self.list.append(val)
        self.avg = sum(self.list) / len(self.list)