from pathlib import Path
from torch.utils.data import DataLoader
from pytorch_lightning import LightningDataModule
import regex as re
from tqdm import tqdm
import logging
from LeafSSL.datasets.train_ds import PretrainDataset
from LeafSSL.datasets.evaluation_ds import PlantEvaluationDataset

logger = logging.getLogger("datamodule")

class PlantDataModule(LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        db_path = Path(cfg['data']['db_path'])
        self.train_plants = []
        self.eval_support_plants = []
        self.eval_query_plants = []
        for plot_folder in tqdm(sorted(db_path.iterdir()), desc="Collecting paths"):
            plot_id = plot_folder.name
            label = int(plot_id.split("_")[-1][1:])

            img_paths = sorted(plot_folder.glob("imgs/*.png"))
            if re.match(cfg['data']['train_regex'], plot_folder.name):
                self.train_plants.extend([(label, img_path) for img_path in img_paths])
            elif re.match(cfg['data']['eval_support_regex'], plot_folder.name):
                self.eval_support_plants.extend([(label, img_path) for img_path in img_paths])
            elif re.match(cfg['data']['eval_query_regex'], plot_folder.name):
                self.eval_query_plants.extend([(label, img_path) for img_path in img_paths])

        logger.info(f"Num imgs: {len(self.train_plants)+len(self.eval_support_plants)+len(self.eval_query_plants)}")
       
    def setup(self, stage=None):
        mean_every_nth_image = self.cfg["data"].get("mean_every_nth_image", 50)
        eval_every_nth_image = self.cfg["data"].get("eval_every_nth_image", 10)
        logger.info("Setting up datasets...")
        if self.cfg['data']['mode'] == "eval_plant":
            logger.info("Setup train subset")
            self.train_subset = PlantEvaluationDataset(self.train_plants[::mean_every_nth_image], self.train_plants[::mean_every_nth_image + 1], name=f'plant_val{self.cfg["data"].get("db_class", "sugarbeet").lower()}')
            logger.info("Setup plant eval")
            self.evaluation_ds =  PlantEvaluationDataset(self.eval_support_plants[::eval_every_nth_image], self.eval_query_plants[::eval_every_nth_image], name=f'plant_val{self.cfg["data"].get("db_class", "sugarbeet").lower()}')
        else:
            self.pretrain_ds = PretrainDataset(self.train_plants,self.cfg)
            self.evaluation_ds = PlantEvaluationDataset(self.eval_support_plants[::eval_every_nth_image], self.eval_query_plants[::eval_every_nth_image], name=f'plant_val{self.cfg["data"].get("db_class", "sugarbeet").lower()}')

    ## Pretrain dataloader
    def train_dataloader(self):
        return DataLoader(
                self.pretrain_ds,
                batch_size=self.cfg['train']['batch_size'],
                shuffle=True,
                num_workers=self.cfg['train']['num_workers'],
                persistent_workers=True,
                pin_memory=True,
                drop_last=True,
                collate_fn=self.pretrain_ds.collate_fn
            )

    ## Validation during pretraining dataloaders
    def val_dataloader(self):
        return DataLoader(
            self.evaluation_ds,
            batch_size=self.cfg['inference']['batch_size'],
            shuffle=False,
            num_workers=self.cfg['inference']['num_workers'],
            persistent_workers=True,
            pin_memory=True,
        )
    
    
    def test_dataloader(self):
        train_subset_loader = DataLoader(
            self.train_subset,
            batch_size=self.cfg['inference']['batch_size'],
            shuffle=False,
            num_workers=self.cfg['inference']['num_workers'],
            persistent_workers=True,
            pin_memory=True
        )
        val_loader = DataLoader(
            self.evaluation_ds,
            batch_size=self.cfg['inference']['batch_size'],
            shuffle=False,
            num_workers=self.cfg['inference']['num_workers'],
            persistent_workers=True,
            pin_memory=True
        )
        return [train_subset_loader, val_loader]



