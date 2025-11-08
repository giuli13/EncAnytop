import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import numpy as np
import os
from os.path import join as pjoin
from data_loaders.get_data import get_dataset
from data_loaders.tensors import truebones_batch_collate



class TruebonesDataModule(pl.LightningDataModule):
    
    def __init__(self, args):
        super().__init__()
        self.args = args

        if self.args.mode == 'train':
            self.train_dataset = get_dataset(num_frames=args.num_frames, split='train', temporal_window=args.temporal_window, objects_subset=args.objects_subset)
            self.val_dataset = get_dataset(num_frames=args.num_frames, split='validation', temporal_window=args.temporal_window, objects_subset=args.objects_subset)

    def prepare_data(self):
        print('Files have been loaded')

    def train_dataloader(self):
        sampler = None
        collate = truebones_batch_collate
        train_loader = DataLoader(
            self.train_dataset, 
            shuffle= True if sampler is None else False, 
            pin_memory=True,
            num_workers=int(os.cpu_count() / 2), 
            batch_size=self.args.batch_size,
            drop_last=True, 
            collate_fn=collate
        )

        return train_loader

    def val_dataloader(self):

        sampler = None
        
        collate = truebones_batch_collate

        val_loader = DataLoader(
            self.val_dataset, 
            shuffle= True if sampler is None else False, 
            pin_memory=True,
            num_workers=int(os.cpu_count() / 2), 
            batch_size=self.args.batch_size,
            drop_last=True, 
            collate_fn=collate
        )

        return val_loader

    def test_dataloader(self):

        sampler = None
        
        collate = truebones_batch_collate

        test_loader = DataLoader(
            self.val_dataset, 
            shuffle= True if sampler is None else False, 
            pin_memory=True,
            num_workers=int(os.cpu_count() / 2), 
            batch_size=self.args.batch_size,
            drop_last=True, 
            collate_fn=collate
        )

        return test_loader

