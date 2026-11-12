from os import makedirs
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from os.path import join, dirname, abspath

import yaml
from LeafSSL.datasets.datamodule import PlantDataModule
import click
import json
import logging

from LeafSSL.utils.configs import get_model_from_config
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s | %(message)s"
)


@click.command()
### Add your options here
@click.option('--config',
              '-c',
              type=str,
              help='path to the eval config file (.yaml)')
def main(config):
    eval_cfg = yaml.safe_load(open(config))
    data = PlantDataModule(eval_cfg)
    results = []

    for exp in eval_cfg["experiments"]:

        print(f"Running: {exp['name']}")

        tb_logger = pl_loggers.TensorBoardLogger(
            f"outputs/{eval_cfg['name']}/" + exp['name'],
            default_hp_metric=False,
        )

        makedirs(tb_logger.log_dir, exist_ok=True)

        model = get_model_from_config(exp)
        
        trainer = Trainer(
            logger=[tb_logger],
            enable_checkpointing=False,
            inference_mode=False
        )
        model.configure_for_evaluation(eval_cfg.get("linear_probing", None),eval_cfg.get("simple_shot", None))
        metrics = trainer.test(model, data)
        results.append({
            "name": exp["name"],
            "metrics": metrics
        })
    
    with open('outputs/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()