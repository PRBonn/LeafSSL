import torch
from LeafSSL.utils.utils import resize_transform
from LeafSSL.datasets.augmentation import DataAugmentationLeaf
from PIL import Image
from tqdm import tqdm
import logging
from torch.utils.data import Dataset
from random import shuffle

logger = logging.getLogger("pretrain_dataset")

class PretrainDataset(Dataset):
    def __init__(self,imgs,cfg):
        super().__init__()
        self.cfg = cfg

        self.plants = []
        pretrain_label_mapping = {}
        for (label,img_path) in tqdm(
            imgs,
            desc="Collecting Train Plants"
        ):
            mask_path = img_path.parent.parent / "masks" / img_path.name
            img_id = img_path.stem
            
            if label not in pretrain_label_mapping:
                pretrain_label_mapping[label] = len(pretrain_label_mapping)
            pretrain_label = pretrain_label_mapping[label]

            self.plants.append((pretrain_label,img_path,mask_path,img_id))
        logger.info(f"Final number train classes: {len(pretrain_label_mapping)}")
        logger.info(f"Num plants Pretrain: {len(self.plants)}")

        shuffle(self.plants)

        self.resize = resize_transform()
        self.aug = DataAugmentationLeaf(self.cfg['data']['crops'])
            

    def __getitem__(self, index):
        label,png_path, mask_path, plant_img_id = self.plants[index]
        rgb = self.resize(Image.open(png_path))

        mask_img = Image.open(mask_path).resize((800, 800), resample=Image.NEAREST)
        aug_output = self.aug(rgb,mask_img)

        return aug_output, plant_img_id, label

    
    def __len__(self):
        return len(self.plants)
    
    def collate_fn(self, batch):
        crop_batch, plant_img_ids, labels = zip(*batch)
        out = {}

        collated_local_crops = torch.stack(
            [
                crops["local_crops"][i]
                for crops in crop_batch
                for i in range(len(crop_batch[0]["local_crops"]))
            ]
        )
        collated_global_crops = torch.stack(
            [
                crops["global_crops"][i]
                for crops in crop_batch
                for i in range(len(crop_batch[0]["global_crops"]))
            ]
        )

        out = {
            "collated_global_crops": collated_global_crops.to(torch.float32),
            "collated_local_crops": collated_local_crops.to(torch.float32)
        }
        return out, list(plant_img_ids), torch.tensor(labels)
