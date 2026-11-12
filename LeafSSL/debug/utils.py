import torch
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt

def to_img(tensor, mean= [0.307493423608804, 0.3957336059803255, 0.16013074933912191], std = [0.133736846117879, 0.15964913221211996, 0.11803696483084854]):
    if isinstance(tensor, torch.Tensor):
        img = tensor.detach().cpu().clone()

        
        mean = torch.tensor(mean).view(-1, 1, 1)
        std = torch.tensor(std).view(-1, 1, 1)

        img = img * std + mean

        # clamp just in case
        img = torch.clamp(img, 0, 1)

        # CHW → HWC
        img = img.permute(1, 2, 0).numpy()
        return img
    else:
        return tensor

def show_tensor_img(img, title="", mean= [0.307493423608804, 0.3957336059803255, 0.16013074933912191], std = [0.133736846117879, 0.15964913221211996, 0.11803696483084854]):
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().clone()

        if mean is not None and std is not None:
            mean = torch.tensor(mean).view(-1, 1, 1)
            std = torch.tensor(std).view(-1, 1, 1)
            img = img * std + mean  # unnormalize

        img = torch.clamp(img, 0, 1)
        img = F.to_pil_image(img)

    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

def show_mask(mask, title=""):
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu()

    # remove singleton dimensions
    mask = mask.squeeze()

    plt.imshow(mask, cmap="gray")
    plt.title(title)
    plt.axis("off")