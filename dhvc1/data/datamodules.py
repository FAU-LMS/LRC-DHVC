import os

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as transforms
import lightning as L

from .datasets import Vimeo90k, Vimeo32, CityscapesDataset, BVI_AOMDataset, OpenImagesDataset, COCODataset

class VIMEO90kDataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("VIMEO90k"), batch_size: int = 32, patch_size = (256, 256), max_frames: int = 7, format: str = "rgb") -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.max_frames = max_frames
        self.format = format

    def setup(self, stage: str) -> None:
        if stage not in ["fit", "test"]:
            raise RuntimeError(f"Dataset VIMEO90k can only be used for training/validation!")
        train_transforms = transforms.RandomCrop(self.patch_size)
        val_transforms = transforms.CenterCrop(self.patch_size)
        self.vimeo_train = Vimeo90k(self.data_dir, rnd_start=True, rnd_temp_order=True, transform=train_transforms, split='train', max_frames=self.max_frames, format=self.format)
        self.vimeo_val = Vimeo90k(self.data_dir, rnd_start=False, rnd_temp_order=False, transform=val_transforms, split='test', max_frames=self.max_frames, format=self.format)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_train, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=True, drop_last=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)

class VIMEO32DataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("VIMEO32"), batch_size: int = 32, patch_size = (256, 256), max_frames: int = 7, mask_type: str = None, depth: list = [None, None], format: str = "rgb") -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.max_frames = max_frames
        self.mask_type = mask_type
        self.depth = depth
        self.format = format

    def setup(self, stage: str) -> None:
        if stage not in ["fit", "test"]:
            raise RuntimeError(f"Dataset VIMEO32 can only be used for training/validation!")
        train_transforms = transforms.RandomCrop(self.patch_size)
        val_transforms = transforms.CenterCrop(self.patch_size)
        self.vimeo_train = Vimeo32(self.data_dir, rnd_start=True, rnd_temp_order=True, transform=train_transforms, split="train", max_frames=self.max_frames, mask_type=self.mask_type, depth=self.depth, format=self.format)
        self.vimeo_val = Vimeo32(self.data_dir, rnd_start=False, rnd_temp_order=False, transform=val_transforms, split="val", max_frames=self.max_frames, mask_type=self.mask_type, depth=self.depth, format=self.format)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_train, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=True, drop_last=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
        
    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.vimeo_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    

class CITYSCAPESDataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("CITYSCAPES"), batch_size: int = 32, patch_size = (256, 256), max_frames: int = 7, format: str = "rgb") -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.max_frames = max_frames
        self.format = format

    def setup(self, stage: str) -> None:
        if stage in ["fit", "test"]:
            train_transforms = transforms.RandomCrop(self.patch_size)
            val_transforms = transforms.CenterCrop(self.patch_size)
            self.cityscapes_train = CityscapesDataset(self.data_dir, rnd_start=True, rnd_temp_order=True, transform=train_transforms, split='train', max_frames=self.max_frames, format=self.format)
            self.cityscapes_val = CityscapesDataset(self.data_dir, rnd_start=False, rnd_temp_order=False, transform=val_transforms, split='val', max_frames=self.max_frames, format=self.format)
        else:
            raise RuntimeError(f"Unknown stage {stage}.")
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.cityscapes_train, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=True, drop_last=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.cityscapes_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.cityscapes_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)


class BVIAOMDataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("BVIAOM"), batch_size: int = 32, patch_size = (256, 256), max_frames: int = 7, format: str = "rgb") -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.max_frames = max_frames
        self.format = format

    def setup(self, stage: str) -> None:
        if stage in ["fit", "test"]:
            train_transforms = transforms.RandomCrop(self.patch_size)
            val_transforms = transforms.CenterCrop(self.patch_size)
            self.bviaom_train = BVI_AOMDataset(self.data_dir, rnd_start=True, rnd_temp_order=True, transform=train_transforms, split='train', max_frames=self.max_frames, format=self.format)
            self.bviaom_val = BVI_AOMDataset(self.data_dir, rnd_start=False, rnd_temp_order=False, transform=val_transforms, split='val', max_frames=self.max_frames, format=self.format)
        else:
            raise RuntimeError(f"Unknown stage {stage}.")
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.bviaom_train, batch_size=self.batch_size, num_workers=2, pin_memory=True, shuffle=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.bviaom_val, batch_size=self.batch_size, num_workers=2, pin_memory=True, shuffle=False)
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.bviaom_val, batch_size=self.batch_size, num_workers=2, pin_memory=True, shuffle=False)

class OPENIMAGESDataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("OPENIMAGES"), batch_size: int = 32, patch_size = (256, 256), format: str = "rgb") -> None:
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.format = format

    def setup(self, stage: str) -> None:
        if stage in ["fit", "test"]:
            train_transforms = transforms.RandomCrop(self.patch_size)
            val_transforms = transforms.CenterCrop(self.patch_size)
            self.openimages_train = OpenImagesDataset(self.data_dir, train_transforms, split="test", format=self.format)
            self.openimages_val = OpenImagesDataset(self.data_dir, val_transforms, split="test", format=self.format)
        else:
            raise RuntimeError(f"Unknown stage {stage}.")
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.openimages_train, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=True, drop_last=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.openimages_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.openimages_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    

class COCODataModule(L.LightningDataModule):
    def __init__(self, data_dir: str = os.getenv("COCO"), batch_size=32, patch_size = (256, 256), format: str = "rgb"):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.format = format
    
    def setup(self, stage: str) -> None:
        if stage in ["fit", "test"]:
            train_transforms = transforms.RandomCrop(self.patch_size)#
            val_transforms = transforms.CenterCrop(self.patch_size)
            self.coco_train = COCODataset(self.data_dir, train_transforms, split="train", format=self.format)
            self.coco_val = COCODataset(self.data_dir, val_transforms, split="val", format=self.format)
            self.coco_test = COCODataset(self.data_dir, val_transforms, split="test", format=self.format)
        else:
            raise RuntimeError(f"Unknown stage {stage}.")
        
    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.coco_train, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=True, drop_last=True)
    
    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.coco_val, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)
    
    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.coco_test, batch_size=self.batch_size, num_workers=8, pin_memory=True, shuffle=False)