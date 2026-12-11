import cv2
import sys
import torch
from tqdm import tqdm
import numpy as np
from pathlib import Path
import argparse
from gen_mask import anns_to_intmask
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def run_sam_on_dataset(args):
    sam_checkpoint = args.checkpoint
    model_type = args.model_type
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device)
    mask_gen = SamAutomaticMaskGenerator(sam)
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    parent = None
    masks = []
    print("START")
    for path in tqdm(sorted(image_dir.rglob("*.png"))):
        if parent is None or path.parent == parent:
            pass
        else:
            out_path = (out_dir / parent.relative_to(image_dir) / "mask.npz")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, *masks)
            masks = []
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        anns = mask_gen.generate(image)
        masks.append(anns_to_intmask(anns, image.shape[:2]))
        parent = path.parent
    out_path = (out_dir / parent.relative_to(image_dir) / "mask.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, *masks)
    print("FINISHED!")


def parse_args(argv):
    parser = argparse.ArgumentParser("Script to run Segment Anything (SAM) on dataset.")
    parser.add_argument("-ckpt", "--checkpoint", type=str, default="sam_vit_h_4b8939.pth", help="Path to SAM checkpoint.")
    parser.add_argument("-mt", "--model-type", type=str, default="vit_h")
    parser.add_argument("-id", "--image-dir", type=str, required=True, help="Path to image directory.")
    parser.add_argument("-od", "--out-dir", type=str, required=True, help="Path to output directory.")
    return parser.parse_args(argv)

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    run_sam_on_dataset(args)