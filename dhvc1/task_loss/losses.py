import os
import torch
import torch.nn as nn

from detectron2.engine.defaults import DefaultPredictor
from detectron2.utils.events import EventStorage
from detectron2.config import get_cfg, LazyConfig

from .deeplabv3plus import network, utils
from torchvision.transforms.functional import normalize as normalize_img

from .utils import convert_instances

class MaskLoss(nn.Module):
    def __init__(self, task="MaskRCNN", device="cpu"):
        super().__init__()
        self.task = task
        self.task_loss_models = nn.ModuleDict({})
        if "MaskRCNN" in task:
            self.task_loss_models.update({"MaskRCNN": MaskRCNN(device=device)})
        if "DeeplabV3+" in task:
            self.task_loss_models.update({"DeeplabV3+": DeeplabV3PlusModel(device=device)})
        if "VitDet" in task:
            self.task_loss_models.update({"VitDet": VitDet(device=device)})
        if "MSE" in task:
            self.task_loss_models.update({"MSE": MSE()})

    def forward(self, orig, rec, mode='train'):
        task_loss = 0
        task_losses = {}
        for k in self.task_loss_models.keys():
            alpha = 0.5 if k == "MaskRCNN" else 1
            tl = alpha * self.task_loss_models[k].forward(orig, rec)
            task_loss = task_loss + tl
            task_losses[f"{mode}_{k}"] = tl.item()
        task_loss = task_loss / len(self.task_loss_models)
        return task_loss, task_losses

class MaskRCNN(nn.Module):
    def __init__(self, model=os.path.join(os.environ["WORK"], "models/Cityscapes/mask_rcnn_R_50_FPN/model_final_af9cf5.pkl"), device='cpu'):
        super().__init__()
        cfg = get_cfg()
        cfg.merge_from_file(os.path.join(os.environ["CONDA_PREFIX"], "lib/python3.10/site-packages/detectron2/model_zoo/configs/Cityscapes/mask_rcnn_R_50_FPN.yaml"))
        cfg.MODEL.WEIGHTS = model
        cfg.MODEL.DEVICE = str(device)
        self.model = DefaultPredictor(cfg=cfg).model
        self.cfg = cfg
        self.device = device
        self.model.to(device)

    def forward(self, orig, rec):
        B, _, H, W = rec.shape
        orig, rec = orig.flip(1) * 255, rec.flip(1) * 255
        inputsOrig = [{"image": orig[b], "height": H, "width": W} for b in range(B)]
        self.model.eval()
        gt_pred = self.model(inputsOrig)
        gt_pred = convert_instances(gt_pred)
        del inputsOrig
        inputsRec = [{"image": rec[b], "height": H, "width": W, "instances": gt_pred[b]} for b in range(B)]
        with EventStorage() as storage:
            self.model.train()
            losses = self.model.forward(inputsRec)
        del gt_pred, inputsRec
        task_loss = losses["loss_cls"] + losses["loss_box_reg"] + losses["loss_mask"] + losses["loss_rpn_cls"] + losses["loss_rpn_loc"]
        return task_loss
    
class DeeplabV3PlusModel(nn.Module):
    def __init__(self, cfg=os.path.join(os.environ["WORK"], "models/Cityscapes/deeplabv3plus/best_deeplabv3plus_mobilenet_cityscapes_os16.pth"), device='cpu'):
        super().__init__()
        self.device = device
        self.model = network.modeling.__dict__["deeplabv3plus_mobilenet"](num_classes=19, output_stride=16)
        utils.set_bn_momentum(self.model.backbone, momentum=0.01)
        checkpoint = torch.load(cfg, map_location=torch.device("cpu"))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(device)
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss(ignore_index=255, reduction="mean")

    def forward(self, orig, rec):
        orig_norm = normalize_img(orig, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        rec_norm = normalize_img(rec, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        gt_pred = self.model(orig_norm).detach().max(dim=1)[1]
        output = self.model.forward(rec_norm)
        task_loss = self.criterion(output, gt_pred)
        return task_loss
    
class VitDet(nn.Module):
    def __init__(self, model=os.path.join(os.environ["WORK"], "models/COCO/CascadeMaskRCNN_VitDet/model_final_f05665.pkl"), device='cpu'):
        super().__init__()
        cfg_path = os.path.join(os.environ["CONDA_PREFIX"], "lib/python3.10/site-packages/detectron2/model_zoo/configs/COCO/cascade_mask_rcnn_vitdet_h_75ep.py")
        cfg = LazyConfig.load(str(cfg_path))
        cfg.train.init_checkpoint = model
        for i in range(3):
            cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.5
        self.model = DefaultPredictor(cfg).model
        self.model.to(device)

    def forward(self, orig, rec):
        B, _, H, W = rec.shape
        orig, rec = orig.flip(1) * 255, rec.flip(1) * 255
        inputsOrig = [{"image": orig[b], "height": H, "width": W} for b in range(B)]
        self.model.eval()
        gt_pred = self.model(inputsOrig)
        gt_pred = convert_instances(gt_pred)
        del inputsOrig
        inputsRec = [{"image": rec[b], "height": H, "width": W, "instances": gt_pred[b]} for b in range(B)]
        with EventStorage() as storage:
            self.model.train()
            losses = self.model.forward(inputsRec)
        del gt_pred, inputsRec
        task_loss = losses["loss_cls"] + losses["loss_box_reg"] + losses["loss_mask"] + losses["loss_rpn_cls"] + losses["loss_rpn_loc"]
        return task_loss

class MSE(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.MSELoss()
    
    def forward(self, orig, rec):
        return self.loss(orig, rec)