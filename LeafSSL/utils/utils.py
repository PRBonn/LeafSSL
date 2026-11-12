from PIL import Image
from torchvision import transforms
import numpy as np
import torch.nn.functional as F
import torch
def make_transform(mean= [0.307493423608804, 0.3957336059803255, 0.16013074933912191], std = [0.133736846117879, 0.15964913221211996, 0.11803696483084854]):
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

def resize_transform(size=800):
    return transforms.Resize((size, size))


def get_mask_tensor(mask_path):
    mask_img = Image.open(mask_path)
    mask = np.array(mask_img, dtype=np.int64)
    return torch.from_numpy(mask) 


def to_patch_mask(mask, patch_size=16):
    # 1. Binary pixel mask [H, W] (0/1)
    if not isinstance(mask, torch.Tensor):
        mask = transforms.ToTensor()(mask)

    # 2. Add batch + channel dims → [1,1,H,W]
    mask = mask.unsqueeze(0)

    # 3. Convert to patch/token mask via max pooling
    patch_mask = F.max_pool2d(
        mask,
        kernel_size=patch_size,
        stride=patch_size
    )

    # 4. Flatten to tokens → [num_patches]
    # patch_mask = (patch_mask > 0)

    return patch_mask.squeeze(0).squeeze(0)  # [H//patch_size, W//patch_size]