import numpy as np
import random
import cv2
from skimage.measure import block_reduce

def anns_to_intmask(anns, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    for i, ann in enumerate(sorted_anns):
        m = ann['segmentation']
        mask[m] = i
    return mask

def intmask_to_mask(mask, depth_start, depth_end):
    new_mask = np.zeros_like(mask, dtype=np.uint8)
    uniques = np.unique(mask)
    for u in uniques:
        new_mask[mask==u] = np.round(random.uniform(0, 1) * 255 + 0.5)
    if new_mask.ndim == 2:
        new_mask = np.expand_dims(new_mask, axis=0)
    masks = {}
    if depth_start == 0:
        masks["0"] = new_mask
    for i in range(1, depth_end):
        new_mask = block_reduce(new_mask, (1, 2, 2), np.mean)
        if i >= depth_start:
            masks[f"{i}"] = new_mask
    return masks

def to_border_mask(mask, depth_start, depth_end):
    masks = {}
    for i in range(depth_start, depth_end):
        masks[f"{i}"] = count_unique_in_blocks(mask, 2**i)
    return masks

def count_unique_in_blocks(array, block_size):
    assert array.ndim == 3 and array.shape[0] == 1 and array.shape[1] % block_size == 0 and array.shape[2] % block_size == 0
    blocks_y, blocks_x = array.shape[1] // block_size, array.shape[2] // block_size
    uniques = np.empty((1, blocks_y, blocks_x))
    for y in range(blocks_y):
        for x in range(blocks_x):
            block = array[0, y*block_size:(y+1)*block_size, x*block_size:(x+1)*block_size]
            uniques[0, y, x] = len(np.unique(block))
    max_value = uniques.max()
    uniques /= max_value
    return uniques

def to_edge_mask(mask, depth_start, depth_end):
    uniques = np.unique(mask)
    mask = np.pad(mask, 1, 'edge')
    edges = np.zeros_like(mask)
    for obj_id in uniques:
        binary = (mask == obj_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(edges, contours, -1, (1), 1)
    edges = edges[1:-1, 1:-1]
    all_edges = {}
    for i in range(depth_start, depth_end):
        all_edges[f"{i}"] = block_reduce(edges, (2**i, 2**i), np.max)
    return all_edges