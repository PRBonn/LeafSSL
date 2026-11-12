from pathlib import Path
import click
from os.path import join, dirname, abspath
from os import makedirs
import subprocess
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import yaml
from LeafSSL.datasets.datamodule import PlantDataModule
import logging

from LeafSSL.models.sigregmodel import SigREGModel
from LeafSSL.utils.configs import override_config


logging.basicConfig(
    level=logging.INFO,
    format="%(name)s | %(message)s"
)

@click.command()
### Add your options here
@click.option('--config',
              '-c',
              type=str,
              help='path to the config file (.yaml)',
              default=join(dirname(abspath(__file__)),'config/config.yaml'))
@click.option('--experiment_name',
              '-n',
              type=str,
              help='Name of the experiment (used for logging).',
              default=None)
@click.option('--override',
              '-o',
              multiple=True,
              type=str,
              help='Override config parameters (e.g., -o train.lr=0.001 -o train.max_epoch=100)')
def main(config, experiment_name, override):
    cfg_path = config
    cfg = yaml.safe_load(open(cfg_path))
    cfg = override_config(cfg, override)
    model = SigREGModel(cfg)
    cfg['git_commit_version'] = str(subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD']).strip())

    data = PlantDataModule(cfg)

    #Add callbacks
    lr_monitor = LearningRateMonitor(logging_interval='step')

    
    checkpoint_saver_best = ModelCheckpoint(
                                filename="best-{epoch:02d}",
                                monitor=f"linear_probe/val_set/mean/shots_{cfg['linear_probing']['save_best']}",     # metric to track
                                mode="min",             # "min" for loss, "max" for accuracy/F1/etc.
                                save_top_k=1,           # keep only the best checkpoint
                                save_last=True)      

    exp_name = experiment_name if experiment_name else cfg['experiment']['id']


    tb_logger = pl_loggers.TensorBoardLogger(
        'outputs/sig_reg_train/' + exp_name,
        default_hp_metric=False
    )
    
    #Setup trainer
    trainer = Trainer(accelerator='auto',
                      num_sanity_val_steps=0,
                       devices=-1,
                       num_nodes=1,
                        strategy="ddp",
                      logger=[tb_logger],
                      max_epochs= cfg['train']['max_epoch'],
                      check_val_every_n_epoch=cfg['train']['val_check_interval'],
                      log_every_n_steps=5,
                      accumulate_grad_batches=cfg['train']['accumulate_grad_batches'],
                      callbacks=[lr_monitor, checkpoint_saver_best])
    
    if trainer.is_global_zero:
        #Save git diff to keep track of all changes
        makedirs(tb_logger.log_dir, exist_ok=True)
        with open(f'{tb_logger.log_dir}/project.diff', 'w+') as diff_file:
            repo_diff = subprocess.run(['git', 'diff'], stdout=subprocess.PIPE)
            diff_file.write(repo_diff.stdout.decode('utf-8'))

    trainer.fit(model, data)


if __name__ == "__main__":
    main()
