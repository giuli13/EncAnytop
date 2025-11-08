import sys
import os
import json
from utils.parser_util import train_args
from utils import dist_util
from data_loaders.truebones.data.truebones_dataloader import TruebonesDataModule
import warnings
import wandb
import torch
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import ModelCheckpoint
from model.encode_all import EncodeAnyTop
from utils.model_util import get_gmdm_args
from absl import app
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "0"

def init_all():
    warnings.filterwarnings("ignore")

    # enable cudnn and its inbuilt auto-tuner to find the best algorithm to use for your hardware
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # useful for run-time
    torch.backends.cudnn.deterministic = True

    # pl.seed_everything(FLAGS.seed)
    torch.cuda.empty_cache()
    

def main(argv):
    init_all()
    args = train_args()
    # project_name = "ABL_perturb_mask"
    wandb.init(project="animcvpr", name="pretrain")
    wandb_logger = WandbLogger()

    directory = "/home/giulia.martinelli-2/Code/pretrain_network/save"
    if not os.path.exists(directory):
        os.makedirs(directory)

    dm = TruebonesDataModule(args=args)
    model = EncodeAnyTop(**get_gmdm_args(args))
    # val_checkpoint = ModelCheckpoint(monitor="Validation/loss", mode="min")
        
    trainer = Trainer(
        default_root_dir=directory,
        accelerator="auto",
        devices=1 if torch.cuda.is_available() else None,  # limiting got iPython runs
        max_epochs=args.n_epochs,
        precision="bf16",
        callbacks=[TQDMProgressBar(refresh_rate=1)],logger=wandb_logger)
    trainer.fit(model, dm)

if __name__ == '__main__':
    app.run(main)