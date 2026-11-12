
from os.path import join, dirname, abspath
import torchvision.transforms.functional as F
import torch
import yaml

import matplotlib.pyplot as plt

from LeafSSL.datasets.datamodule import PlantDataModule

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

cfg_path = join(dirname(abspath(__file__)), '../config/sigreg_from_scratch.yaml')
cfg = yaml.safe_load(open(cfg_path))
data = PlantDataModule(cfg)
data.setup()

for imgs, plant_img_id, plot_id in data.train_dataloader():
    if isinstance(imgs, dict):
        print(imgs.keys())  # Should show the different crop types
        for crop_type in ["collated_global_crops", "collated_local_crops"]:
            B = len(imgs[crop_type])
            fig, axs = plt.subplots(B, figsize=(4 , 4 * B))
            for b in range(B):
                plt.sca(axs[b])
                show_tensor_img(imgs[crop_type][b], f"{crop_type} RGBA Image")
            plt.tight_layout()
            plt.show()

