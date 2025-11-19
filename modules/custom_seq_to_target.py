import torch
import pytorch_lightning as pl
from ptls.frames.supervised.seq_to_target import SequenceToTarget

class SequenceToTargetWithTypeConversion(SequenceToTarget):
    """
    SequenceToTarget extension that automatically handles type conversion for loss and metrics
    
    - Loss function uses float type targets
    - Metrics use long type targets
    """
    
    def training_step(self, batch, _):
        x, y = batch
        y_h = self(x)
        
        # Loss calculation uses float type
        loss = self.loss(y_h, y.float())
        
        # Metrics calculation uses long type
        for name, mf in self.train_metrics.items():
            mf(y_h, y.long())
            self.log(f'train/{name}', mf, prog_bar=True)
        
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        y_h = self(x)
        
        # Loss calculation uses float type
        self.log('val_loss', self.loss(y_h, y.float()))
        
        # Metrics calculation uses long type
        for name, mf in self.valid_metrics.items():
            mf(y_h, y.long())
