import logging
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm
from random import shuffle

from LeafSSL.utils.utils import resize_transform, to_patch_mask,make_transform

logger = logging.getLogger("evaluation_dataset")

class PlantEvaluationDataset(Dataset):
    def __init__(self, support_imgs, query_imgs,name=""):
        super().__init__()
        self.name = name

        self.img_id_by_class = [{},{}]  #support, query
        self.index_map = []

        for i,imgs in enumerate([support_imgs,query_imgs]):
            shuffle(imgs)
            for (label,img_path) in tqdm(
                imgs,
                desc="Collecting Support Plants" if i==0 else "Collecting Query Plants"
            ):
                mask_path = img_path.parent.parent / "masks" / img_path.name
                img_id = img_path.stem
                self.img_id_by_class[i].setdefault(label, []).append(img_id)
                self.index_map.append((label,img_path,mask_path,img_id))
            for c, ids in self.img_id_by_class[i].items():
                logger.info(f"Class {c}: {len(ids)} plants")
            logger.info(f"Total classes: {len(self.img_id_by_class[i])}")

        self.to_normalized_tensor = make_transform()
        self.resize = resize_transform()

    
    def __getitem__(self, index):
        label, plant_img_path, mask_image_path, img_id = self.index_map[index]
        rgb = Image.open(plant_img_path)
        mask_img = Image.open(mask_image_path).resize((800, 800), resample=Image.NEAREST)
        mask = to_patch_mask(mask_img)
        return self.to_normalized_tensor(self.resize(rgb)), mask, img_id, label

    def __len__(self):
        return len(self.index_map)

    def get_id_by_class(self):
        return self.img_id_by_class
    

