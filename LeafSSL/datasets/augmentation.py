# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This file is based on code from the DINOv3 repository.
# Modified and extended by Paul Nelson Becker for
# leaf-specific data augmentation in LeafSSL.
#
# Modifications include leaf-aware cropping, segmentation-mask-based
# bounding box extraction, and integration of additional augmentation
# strategies.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import random
import numpy as np
import torch
from torchvision.transforms import v2
from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform
from LeafSSL.datasets.roggiolaniaug import RoggiolaniTransform
from LeafSSL.datasets.moummadaug import MoummadTransform

logger = logging.getLogger("augmentation")


class DataAugmentationLeaf(object):
    def __init__(
        self,
        crops_cfg
    ):
        self.use_leaf_crops = crops_cfg.get("use_leaf_crops", False)
        self.min_leaves_per_plant = crops_cfg.get("global_is_local_p", 3)
        self.global_is_local_p = crops_cfg.get("global_is_local_p", 0.0)
        self.local_crops_number = crops_cfg["local_crops_number"]
        
        global_crops_scale = crops_cfg["global_crops_scale"]
        local_crops_scale = crops_cfg["local_crops_scale"]
        global_crops_size = crops_cfg["global_crops_size"]
        local_crops_size = crops_cfg["local_crops_size"]
        mean=crops_cfg.get("rgb_mean",IMAGENET_DEFAULT_MEAN)
        std=crops_cfg.get("rgb_std",IMAGENET_DEFAULT_STD)
        patch_size = crops_cfg.get("patch_size",16)
        horizontal_flips=crops_cfg.get("horizontal_flips", True)
        vertical_flips=crops_cfg.get("vertical_flips", True)
        use_moummad_aug=crops_cfg.get("use_moummad_aug", False)
        use_dino_aug=crops_cfg.get("use_dino_aug", False)
        use_roggiolani_aug=crops_cfg.get("use_roggiolani_aug", False)


        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {self.local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"patch_size: {patch_size}")
        logger.info(f"vertical_flips: {vertical_flips}")
        logger.info(f"horizontal_flips: {horizontal_flips}")
        logger.info(f"use_moummad_aug: {use_moummad_aug}")
        logger.info(f"use_dino_aug: {use_dino_aug}")
        logger.info(f"use_roggiolani_aug: {use_roggiolani_aug}")
        logger.info(f"use_leaf_crops: {self.use_leaf_crops}")
        logger.info(f"global_is_local_p: {self.global_is_local_p}")

        self.geometric_augmentation_global = v2.Compose(
            [
                v2.RandomResizedCrop(
                    global_crops_size,
                    scale=global_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
                v2.RandomVerticalFlip(p=0.5 if vertical_flips else 0.0)
            ]
        )



        moummad_block = v2.RandomApply([MoummadTransform], p=1.0 if use_moummad_aug else 0.0)

        roggiolani_block = v2.RandomApply([RoggiolaniTransform], p=1.0 if use_roggiolani_aug else 0.0)


        dino_global1_block = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8 if use_dino_aug else 0.0,
                ),
                v2.RandomGrayscale(p=0.2 if use_dino_aug else 0.0),
                v2.RandomApply([GaussianBlur(p=1.0 )], p=1.0 if use_dino_aug else 0.0)
            ]
        )


        dino_global2_block = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8 if use_dino_aug else 0.0,
                ),
                v2.RandomGrayscale(p=0.2 if use_dino_aug else 0.0),
                v2.RandomApply([GaussianBlur(p=0.1)], p=1.0 if use_dino_aug else 0.0),
                v2.RandomApply([v2.RandomSolarize(threshold=128, p=0.2)], p=0.2 if use_dino_aug else 0.0)
            ]
        )

        dino_local_block = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8 if use_dino_aug else 0.0,
                ),
                v2.RandomGrayscale(p=0.2 if use_dino_aug else 0.0),
                v2.RandomApply([GaussianBlur(p=0.5)], p=1.0 if use_dino_aug else 0.0)
            ]
        )

        self.normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        self.geometric_augmentation_local = v2.Compose(
            [
                v2.RandomResizedCrop(
                    local_crops_size,
                    scale=local_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0)
            ]
        )

        self.leaf_bbox_transfo = v2.Compose([
            v2.Resize(local_crops_size, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(local_crops_size),
            v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            v2.RandomVerticalFlip(p=0.5 if vertical_flips else 0.0)
        ])           

        self.toTensor = v2.ToTensor()

        self.global_transfo1 = v2.Compose(
            [roggiolani_block, moummad_block, dino_global1_block, self.normalize]
        )
        self.global_transfo2 = v2.Compose(
            [roggiolani_block, moummad_block, dino_global2_block, self.normalize]
        )
        self.local_transfo = v2.Compose([roggiolani_block, moummad_block, dino_local_block, self.normalize])
           

    def __call__(self, image, mask):
        output = {}
        global_is_local = random.random() < self.global_is_local_p

        mask_t = torch.tensor(np.asarray(mask, dtype=np.uint8))
        if self.use_leaf_crops:
            leaf_ids = torch.unique(mask_t)
            leaf_ids = leaf_ids[leaf_ids != 0]  # Remove background
            # Find valid leaf IDs with sufficient pixels
            valid_leaf_ids = leaf_ids[(mask_t.unsqueeze(0) == leaf_ids.view(-1, 1, 1)).sum(dim=(1, 2)) >= mask_t.numel() * 0.01] 
            if len(valid_leaf_ids) >= self.min_leaves_per_plant:
                leaf_bboxes = []
                # Select leaf IDs from largest to smallest; if not enough, cycle the list to reach desired number
                # Compute pixel counts per valid leaf
                counts = (mask_t.unsqueeze(0) == valid_leaf_ids.view(-1, 1, 1)).sum(dim=(1, 2))
                # Sort valid_leaf_ids by descending area
                sorted_idx = torch.argsort(counts, descending=True)
                sorted_ids = valid_leaf_ids[sorted_idx]
                # Repeat/cycle sorted_ids to have exactly local_crops_number entries
                repeats = (self.local_crops_number + len(sorted_ids) - 1) // len(sorted_ids)
                tiled = sorted_ids.repeat(repeats)
                sampled_ids = tiled[: self.local_crops_number]

                for lid in sampled_ids:
                    y, x = torch.where(mask_t == lid)
                    if len(y) > 0:
                        leaf_bboxes.append((x.min().item(), y.min().item(), x.max().item(), y.max().item(), lid.item()))
        
        
        if global_is_local and  self.use_leaf_crops and len(valid_leaf_ids) >= self.min_leaves_per_plant:
            output["global_crops"] = []
            for bbox_data in leaf_bboxes[:2]: 
                x_min, y_min, x_max, y_max, lid = bbox_data
                w, h = x_max - x_min, y_max - y_min
                # Add padding and ensure crop fits in image
                pad = max(w, h) * 0.2
                x1 = max(0, int(x_min - pad))
                y1 = max(0, int(y_min - pad))
                x2 = min(image.width, int(x_max + pad))
                y2 = min(image.height, int(y_max + pad))
                
                crop_img = image.crop((x1, y1, x2, y2))
                im_base = self.geometric_augmentation_global(crop_img)
                global_local_crop = self.global_transfo1(im_base)
                output["global_crops"].append(global_local_crop)
        else:
            im1_base = self.geometric_augmentation_global(image)
            global_crop_1 = self.global_transfo1(im1_base)

            im2_base = self.geometric_augmentation_global(image)
            global_crop_2 = self.global_transfo2(im2_base)

            
            output["global_crops"] = [global_crop_1, global_crop_2]


        # local crops:
        if self.use_leaf_crops and len(valid_leaf_ids) >= self.min_leaves_per_plant:
            # Create local crops around leaf bounding boxes
            local_crops_out = []
            for bbox_data in leaf_bboxes: 
                x_min, y_min, x_max, y_max, lid = bbox_data
                w, h = x_max - x_min, y_max - y_min
                # Add padding and ensure crop fits in image
                pad = max(w, h) * 0.2
                x1 = max(0, int(x_min - pad))
                y1 = max(0, int(y_min - pad))
                x2 = min(image.width, int(x_max + pad))
                y2 = min(image.height, int(y_max + pad))
                
                crop_img = image.crop((x1, y1, x2, y2))
                leaf_crop = self.leaf_bbox_transfo(crop_img)
                # Resize to local_crops_size
                leaf_crop = self.local_transfo(leaf_crop)
                local_crops_out.append(leaf_crop)
            output["local_crops"] = local_crops_out
        else:
            local_crops = [
                self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
            ]
            output["local_crops"] = local_crops

        return output
