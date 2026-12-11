import torch
import torchvision.transforms.functional as tvf


def controlled_blur(image: torch.Tensor, mask: torch.Tensor, max_sigma: float) -> torch.Tensor:
    """
    Blurs `image` with a locally controllable strength.

    Args:
        image: (..., C, H, W) tensor.
        mask: tensor broadcastable to `image`'s spatial dims (e.g. (H, W) or
            (..., 1, H, W)), with values in [0, 1]. 0 gives maximum blur
            (sigma = max_sigma), 1 gives no blur at all.
        max_sigma: standard deviation of the Gaussian blur applied where
            mask == 0.

    Returns:
        Tensor of the same shape as `image`, blurred with a strength that
        varies pixelwise according to `mask`.
    """
    if max_sigma <= 0:
        return image

    kernel_size = 2 * max(1, round(3 * max_sigma)) + 1
    blurred = tvf.gaussian_blur(image, kernel_size=kernel_size, sigma=max_sigma)

    mask = mask.clamp(0, 1).to(image.dtype)
    return mask * image + (1 - mask) * blurred
