import torch
import numpy as np
from skimage import measure

from detectron2.structures import Instances, PolygonMasks


def convert_instances(predictedInstances):
    convInstances = []
    for instance_dict in predictedInstances:
        instance = instance_dict['instances']
        polygons = []
        for instance_mask in instance.pred_masks:
            polygons.append(binary_mask_to_polygon(instance_mask))
        polygonmask = PolygonMasks(polygons)
        convInstances.append(Instances(instance.image_size, gt_boxes=instance.pred_boxes, gt_classes=instance.pred_classes, gt_masks=polygonmask))
    return convInstances

def close_contour(contour):
    if not np.array_equal(contour[0], contour[-1]):
        contour = np.vstack((contour, contour[0]))
    return contour

def binary_mask_to_polygon(binary_mask, tolerance=0, asListandRound=False):
    if isinstance(binary_mask, torch.Tensor):
        binary_mask = binary_mask.cpu().numpy()
    polygons = []
    # pad mask to close contours of shapes which start and end at an edge
    padded_binary_mask = np.pad(binary_mask, pad_width=1, mode='constant', constant_values=0)
    contours = measure.find_contours(padded_binary_mask, 0.5)
    for i in range(len(contours)):
        contours[i] = np.subtract(contours[i], 1)
    for contour in contours:
        contour = close_contour(contour)
        contour = measure.approximate_polygon(contour, tolerance)
        if len(contour) < 3:
            continue
        contour = np.flip(contour, axis=1)
        segmentation = contour.ravel().tolist()
        # after padding and subtracting 1 we may get -0.5 points in our segmentation
        segmentation = [0 if i < 0 else i for i in segmentation]
        if not asListandRound:
            polygons.append(np.asarray(segmentation, dtype="float64"))
        else:
            polygons.append([round(s) for s in segmentation])
    return polygons