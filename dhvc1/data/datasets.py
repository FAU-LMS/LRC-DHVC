import random
from pathlib import Path
from PIL import Image

import numpy as np
import torch
from torchvision.transforms import v2 as transforms
from torchvision import tv_tensors
from torch.utils.data import Dataset
from .video_reader import Reader
import yuvio
from sam import intmask_to_mask, to_border_mask, to_edge_mask
from transforms.functional import rgb2ycbcr, ycbcr2rgb, ycbcr420_to_444

class Vimeo90k(Dataset):
    def __init__(self, root, rnd_start=False, rnd_temp_order=False, transform=None, split='train', max_frames=5, format="rgb"):
        super().__init__()
        if transform is None:
            raise RuntimeError("Transform must be applied.")
        
        splitfile = Path(f"{root}/sep_{split}list.txt")
        splitdir = Path(f"{root}/sequences")

        if not splitfile.is_file():
            raise RuntimeError(f'Invalid file "{splitfile}".')
        if not splitdir.is_dir():
            raise RuntimeError(f'Invalid directory "{splitdir}".')
        
        with open(splitfile, "r") as f_in:
            self.sample_folders = [splitdir / f.strip() for f in f_in]

        self.max_frames = max_frames
        self.rnd_start = rnd_start
        self.rnd_temp_order = rnd_temp_order
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.format = format

    def __getitem__(self, index):
        sample_folder = self.sample_folders[index]
        samples = sorted(f for f in sample_folder.iterdir() if f.is_file())
        tot_frames = len(samples)
        num_frames = tot_frames if self.max_frames > tot_frames else self.max_frames
        if self.rnd_start and tot_frames > num_frames:
            start_idx = random.randint(0, tot_frames - num_frames - 1)
        else:
            start_idx = 0
        frame_paths = samples[start_idx:start_idx+num_frames]

        frames = np.concatenate(
            [np.asarray(Image.open(p).convert("RGB")) for p in frame_paths], axis=-1
        )
        frames = self.pre_transform(frames)
        frames = torch.chunk(self.transform(frames), num_frames)
        if self.format == "rgb":
            pass
        elif self.format == "yuv":
            frames = [rgb2ycbcr(f) for f in frames]
        else:
            raise RuntimeError(f"Unknown format {self.format}!")

        if self.rnd_temp_order:
            if random.random() < 0.5:
                frames = frames[::-1]
        #if self.max_frames == 1:
        #    frames = frames[0]
        return frames

    def __len__(self):
        return len(self.sample_folders)
    

class Vimeo32(Dataset):
    def __init__(self, root, rnd_start=False, rnd_temp_order=False, transform=None, split='train', max_frames=5, mask_type=None, depth=[None, None], format="rgb"):
        super().__init__()
        if transform is None:
            raise RuntimeError("Transform must be applied.")
        
        assert split in ["train", "val"]

        self.rnd_start = rnd_start
        self.rnd_temp_order = rnd_temp_order
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.max_frames = max_frames
        self.mask_type = mask_type
        self.format = format

        assert mask_type in [None, "object", "border", "edge"]
        if mask_type is not None:
            assert isinstance(depth, list) and len(depth) == 2 and depth[0] is not None and depth[1] is not None
        self.depth_start = depth[0]
        self.depth_end = depth[1]

        data_dir = Path(root) / "clips"
        sample_folders = [p for d in data_dir.iterdir() if d.is_dir() for p in d.iterdir() if p.is_dir() and p.glob("*.png")]
        split_index = round(0.9 * len(sample_folders))
        if split == "train":
            self.sample_folders = sample_folders[:split_index] ### First 90 % of clips
        else:
            self.sample_folders = sample_folders[split_index:] ### Last 10 % of clips

    def __getitem__(self, index):
        sample_folder = self.sample_folders[index]
        samples = sorted(sample_folder.glob("*.png"))
        tot_frames = len(samples)
        num_frames = tot_frames if self.max_frames > tot_frames else self.max_frames
        if self.rnd_start and tot_frames > num_frames:
            start_idx = random.randint(0, tot_frames - num_frames - 1)
        else:
            start_idx = 0
        frame_paths = samples[start_idx:start_idx+num_frames]
        frames = [np.asarray(Image.open(p).convert("RGB")) for p in frame_paths]
        masks = None
        if self.mask_type is not None:
            mask = np.load(sample_folder / "mask.npz")
            masks = np.stack([mask[f"arr_{i}"]for i in range(len(mask))][start_idx:start_idx+num_frames], axis=0)
            masks = tv_tensors.Mask(torch.from_numpy(masks))

        frames = np.concatenate(
            frames, axis=-1
        )
        frames = self.pre_transform(frames)
        frames, masks = self.transform(frames, masks)
        frames = torch.chunk(frames, num_frames)
        if self.mask_type is not None:
            masks = torch.unbind(masks, dim=0)
            if self.mask_type == "object":
                masks = [intmask_to_mask(m.numpy(), depth_start=self.depth_start, depth_end=self.depth_end) for m in masks]
            elif self.mask_type == "border":
                masks = [to_border_mask(m.numpy(), depth_start=self.depth_start, depth_end=self.depth_end) for m in masks]
            elif self.mask_type == "edge":
                masks = [to_edge_mask(m.numpy(), depth_start=self.depth_start, depth_end=self.depth_end) for m in masks]
            new_masks = []
            for tm in masks:
                t = {}
                for m in tm:
                    t[m] = torch.from_numpy(tm[m]).float()
                new_masks.append(t)
            masks = new_masks
        else:
            masks = [None]

        if self.format == "rgb":
            pass
        elif self.format == "yuv":
            frames = [rgb2ycbcr(f) for f in frames]
        else:
            raise RuntimeError(f"Unknown format {self.format}!")

        if self.rnd_temp_order:
            if random.random() < 0.5:
                frames = frames[::-1]
                masks = masks[::-1]
        #if self.max_frames == 1:
        #    frames = frames[0]
        #    masks = masks[0]
        if self.mask_type is not None:
            return frames, masks
        return frames

    def __len__(self):
        return len(self.sample_folders)

class CityscapesDataset(Dataset):
    def __init__(self, root, rnd_start=False, rnd_temp_order=False, transform=None, split='train', max_frames=5, format="rgb"):
        super().__init__()
        if transform is None:
            raise RuntimeError("Transform must be applied.")
        
        self.max_frames = max_frames
        self.rnd_start = rnd_start
        self.rnd_temp_order = rnd_temp_order
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.format = format
        
        self.frame_dir = Path(f"{root}/leftImg8bit_sequence/{split}")
        if not self.frame_dir.is_dir():
            raise RuntimeError(f'Invalid frame directory "{self.frame_dir}".')
        
        self.sequences = []
        active_seq = []
        old_city, old_seq, old_frame = None, None, None
        for p in sorted(self.frame_dir.rglob("*.png")):
            city, seq_nr, frame_nr = p.name.split("_")[:3]
            frame_nr = int(frame_nr)
            if city != old_city or seq_nr != old_seq or frame_nr > old_frame + 1:
                if active_seq:
                    self.sequences.append(active_seq)
                active_seq = []
            active_seq.append(p)
            old_city, old_seq, old_frame = city, seq_nr, frame_nr

    def __getitem__(self, index):
        paths = self.sequences[index]
        tot_frames = len(paths)
        num_frames = tot_frames if self.max_frames > tot_frames else self.max_frames
        if self.rnd_start:
            start_idx = random.randint(0, tot_frames - num_frames - 1)
        else:
            start_idx = 0
        frame_paths = paths[start_idx:start_idx+num_frames]
        
        frames = np.concatenate(
            [np.asarray(transforms.Resize((512, 1024))(Image.open(p).convert("RGB"))) for p in frame_paths], axis=-1
        )
        frames = self.pre_transform(frames)
        frames = torch.chunk(self.transform(frames), num_frames)
        if self.format == "rgb":
            pass
        elif self.format == "yuv":
            frames = [torch.cat((rgb2ycbcr(f[:3]), f[3:]), dim=0) for f in frames]
        else:
            raise RuntimeError(f"Unknown format {self.format}!")

        if self.rnd_temp_order:
            if random.random() < 0.5:
                frames = frames[::-1]
        #if self.max_frames == 1:
        #    frames = frames[0]
        return frames
    
    def __len__(self):
        return len(self.sequences)
    

class BVI_AOMDataset(Dataset):
    def __init__(self, root, rnd_start=False, rnd_temp_order=False, transform=None, split='train', max_frames=5, format="rgb"):
        super().__init__()
        if transform is None:
            raise RuntimeError("Transform must be applied.")
        
        self.max_frames = max_frames
        self.rnd_start = rnd_start
        self.rnd_temp_order = rnd_temp_order
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.format = format

        if split == 'train':
            directories = ["272p", "544p", "1088p", "2176p"]
        elif split == 'val':
            directories = ["272p"]
        self.sequences = []
        for d in directories:
            dir_path = Path(f"{root}/{d}")
            self.sequences.extend(list(dir_path.glob("*.yuv")))

    def __getitem__(self, index):
        yuv_file = self.sequences[index]
        file_name = yuv_file.name
        if file_name.startswith("D"):
            width, height = 480, 272
        elif file_name.startswith("C"):
            width, height = 960, 544
        elif file_name.startswith("B"):
            width, height = 1920, 1088
        elif file_name.startswith("A"):
            width, height = 3840, 2176
        else:
            raise RuntimeError("Unknown class!")
        
        num_frames = 64 if self.max_frames > 64 else self.max_frames
        if self.rnd_start and 64 > num_frames:
            start_idx = random.randint(0, 64 - num_frames - 1)
        else:
            start_idx = 0
        frames = yuvio.mimread(yuv_file, width, height, pixel_format="yuv420p10le", index=start_idx, count=num_frames)
        new_frames = []
        for f in frames:
            y = np.expand_dims(f.y, 0) / 1024
            uv = np.stack((f.u, f.v), 0) / 1024
            yuv = np.transpose(ycbcr420_to_444(y, uv), (1, 2, 0))
            new_frames.append(yuv)
        frames = np.concatenate(new_frames, axis=-1)
        frames = self.pre_transform(frames)
        frames = torch.chunk(self.transform(frames), num_frames)
        if self.format == "rgb":
            frames = [ycbcr2rgb(f) for f in frames]
        elif self.format == "yuv":
            pass
        else:
            raise RuntimeError(f"Unknown format {self.format}!")

        if self.rnd_temp_order:
            if random.random() < 0.5:
                frames = frames[::-1]
        #if self.max_frames == 1:
        #    frames = frames[0]
        return frames

    def __len__(self):
        return len(self.sequences)


class CityscapesCompressDataset(Dataset):
    def __init__(self, root):
        super().__init__()
        self.root_path = Path(f"{root}/leftImg8bit_sequence/val")
        self.sequences = []
        active_seq = []
        old_city, old_seq, old_frame = None, None, None
        for p in sorted(Path(self.root_path).rglob("*.png")):
            city, seq_nr, frame_nr = p.name.split("_")[:3]
            frame_nr = int(frame_nr)
            if city != old_city or seq_nr != old_seq or frame_nr > old_frame + 1:
                if active_seq:
                    self.sequences.append(active_seq)
                active_seq = []
            active_seq.append(p)
            old_city, old_seq, old_frame = city, seq_nr, frame_nr
        if active_seq:
            self.sequences.append(active_seq)
        
    def __getitem__(self, index):
        paths = self.sequences[index]
        reader = Reader(paths, 2048, 1024)
        city, seq, frame = paths[0].name.split("_")[:3]
        yuv_path = Path(self.root_path) / city / f"{city}_{seq}_{frame}.yuv"
        return reader, [yuv_path, paths], 8
    
    def __len__(self):
        return len(self.sequences)
    

class OpenImagesDataset(Dataset):
    def __init__(self, root, transform=None, split='train', format='rgb'):
        super().__init__()
        self.root_path = Path(f"{root}/{split}/data")
        self.images = sorted(self.root_path.glob("*.jpg"))
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.format = format

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        img = self.pre_transform(img)
        if self.transform is not None:
            img = self.transform(img)
        if self.format == "rgb":
            pass
        elif self.format == "yuv":
            img = rgb2ycbcr(img)
        else:
            raise RuntimeError(f"Unknown format {self.format}!")
        return img

    def __len__(self):
        return len(self.images)
    
class COCODataset(Dataset):
    def __init__(self, root, transform=None, split='train', format='rgb'):
        super().__init__()
        self.root_path = Path(f"{root}/{split}")
        self.images = sorted(self.root_path.glob("*.jpg"))
        self.pre_transform = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True)])
        self.transform = transform
        self.format = format

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        img = self.pre_transform(img)
        if self.transform is not None:
            if img.shape[-1] < 256 or img.shape[-2] < 256:
                factor = max(256 // img.shape[-2], 256 // img.shape[-1]) + 1
                img = transforms.functional.resize(img, (factor*img.shape[-2], factor*img.shape[-1]))
            img = self.transform(img)
        if self.format == "rgb":
            pass
        elif self.format == "yuv":
            img = rgb2ycbcr(img)
        else:
            raise RuntimeError(f"Unknown format {self.format}!")
        return img

    def __len__(self):
        return len(self.images)
