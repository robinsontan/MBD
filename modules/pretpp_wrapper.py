"""
Wrapper module for integrating EasyTPP (pretpp) Temporal Point Process models into MBD.
This implements Scheme C - high-intrusion integration with direct embedding of TPP models.
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict, Optional, Any
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR

from easy_tpp.model.torch_model.torch_thp import THP
from easy_tpp.model.torch_model.torch_basemodel import TorchBaseModel
from ptls.data_load.padded_batch import PaddedBatch


class EasyTPPModelConfig:
    """Configuration class for EasyTPP models to match their expected config structure."""
    
    def __init__(
        self,
        num_event_types: int = 58,
        hidden_size: int = 128,
        time_emb_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        use_ln: bool = True,
        loss_integral_num_sample_per_step: int = 20,
        pad_token_id: int = 0,
        use_mc_samples: bool = False,
        thinning: Optional[Any] = None,
        gpu: int = -1,
    ):
        self.num_event_types = num_event_types
        self.num_event_types_pad = num_event_types + 3  # +3 for [PAD], [BOS], [EOS]
        self.hidden_size = hidden_size
        self.time_emb_size = time_emb_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.use_ln = use_ln
        self.loss_integral_num_sample_per_step = loss_integral_num_sample_per_step
        self.pad_token_id = pad_token_id
        self.use_mc_samples = use_mc_samples
        self.thinning = thinning
        self.gpu = gpu


class PreTPPWrapper(pl.LightningModule):
    """
    PyTorch Lightning wrapper for EasyTPP models (THP - Transformer Hawkes Process).
    
    This wrapper:
    - Builds a THP SeqEncoder with configurable hyperparameters
    - Handles batch mapping from MBD fields (trx_event_time -> timestamps, event_type -> types)
    - Implements MTPP/TPP loss computation
    - Configures optimizer and scheduler
    - Preserves seq_lens masking from PaddedBatch
    - Outputs embeddings compatible with downstream MBD pipeline
    """
    
    def __init__(
        self,
        # Model architecture params
        num_types: int = 58,
        time_scale: float = 1.0,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        # Training params
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        lr_scheduler_step_size: int = 5,
        lr_scheduler_gamma: float = 0.5,
        scheduler_type: str = 'step',  # 'step' or 'cosine'
        # Loss params
        loss_integral_samples: int = 20,
        # Field mapping params
        time_field: str = 'trx_event_time',
        type_field: str = 'event_type',
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Store field names for batch mapping
        self.time_field = time_field
        self.type_field = type_field
        self.time_scale = time_scale
        
        # Initialize EasyTPP model config
        model_config = EasyTPPModelConfig(
            num_event_types=num_types,
            hidden_size=d_model,
            time_emb_size=d_model,
            num_layers=n_layers,
            num_heads=n_heads,
            dropout_rate=dropout,
            use_ln=True,
            loss_integral_num_sample_per_step=loss_integral_samples,
            pad_token_id=0,
            use_mc_samples=False,
            thinning=None,
            gpu=-1  # Let PyTorch Lightning handle device management
        )
        
        # Initialize THP model (Transformer Hawkes Process)
        self.seq_encoder = THP(model_config)
        
        # Metric name for checkpointing
        self.metric_name = 'valid_loss'
        
    def _prepare_batch(self, batch: PaddedBatch):
        """
        Convert MBD PaddedBatch format to EasyTPP expected format.
        
        Args:
            batch: PaddedBatch with fields like trx_event_time, event_type, etc.
            
        Returns:
            tuple: (time_seqs, time_delta_seqs, type_seqs, batch_non_pad_mask, attention_mask)
        """
        # Extract time and type sequences from PaddedBatch
        time_seqs = batch.payload[self.time_field]  # [batch_size, seq_len]
        type_seqs = batch.payload[self.type_field]  # [batch_size, seq_len]
        
        # Ensure type_seqs are long integers (for embedding lookup)
        type_seqs = type_seqs.long()
        
        # Ensure time_seqs are float
        time_seqs = time_seqs.float()
        
        # Scale time if needed (normalize to reasonable range)
        time_seqs = time_seqs * self.time_scale
        
        # Compute time deltas (difference between consecutive events)
        time_delta_seqs = torch.zeros_like(time_seqs)
        time_delta_seqs[:, 1:] = time_seqs[:, 1:] - time_seqs[:, :-1]
        time_delta_seqs[:, 0] = 0.0  # First event has no previous event
        
        # Clamp negative deltas to zero (in case of non-sorted sequences)
        time_delta_seqs = torch.clamp(time_delta_seqs, min=0.0)
        
        # Get sequence lengths and create masks
        seq_lens = batch.seq_lens  # [batch_size]
        batch_size, max_len = time_seqs.shape
        
        # Create non-padding mask: True for real events, False for padding
        # Shape: [batch_size, seq_len]
        batch_non_pad_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=time_seqs.device)
        for i, seq_len in enumerate(seq_lens):
            batch_non_pad_mask[i, :seq_len] = True
        
        # Create causal attention mask for transformer
        # Shape: [batch_size, seq_len, seq_len]
        attention_mask = torch.triu(
            torch.ones(max_len, max_len, device=time_seqs.device),
            diagonal=1
        ).bool()
        attention_mask = attention_mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Apply padding mask to attention mask
        # Events should not attend to padding positions
        padding_mask = ~batch_non_pad_mask.unsqueeze(1)  # [batch_size, 1, seq_len]
        attention_mask = attention_mask | padding_mask
        
        # Invert mask for EasyTPP convention (True = can attend, False = cannot attend)
        attention_mask = ~attention_mask
        
        return time_seqs, time_delta_seqs, type_seqs, batch_non_pad_mask, attention_mask
    
    def forward(self, batch: PaddedBatch):
        """
        Forward pass through the model.
        
        Args:
            batch: PaddedBatch from MBD data loader
            
        Returns:
            torch.Tensor: Embeddings of shape [batch_size, hidden_size]
        """
        time_seqs, time_delta_seqs, type_seqs, batch_non_pad_mask, attention_mask = self._prepare_batch(batch)
        
        # Get encoder outputs
        # Shape: [batch_size, seq_len, hidden_size]
        enc_output = self.seq_encoder.forward(time_seqs, type_seqs, attention_mask)
        
        # Extract embeddings: use the last valid position for each sequence
        batch_size = enc_output.shape[0]
        seq_lens = batch.seq_lens
        
        # Create index tensor for gathering last valid embeddings
        last_indices = (seq_lens - 1).clamp(min=0)  # [batch_size]
        last_indices = last_indices.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1]
        last_indices = last_indices.expand(-1, -1, enc_output.shape[2])  # [batch_size, 1, hidden_size]
        
        # Gather last valid embeddings
        embeddings = torch.gather(enc_output, 1, last_indices).squeeze(1)  # [batch_size, hidden_size]
        
        return embeddings
    
    def _compute_loss(self, batch: PaddedBatch):
        """
        Compute TPP loss (negative log-likelihood).
        
        Args:
            batch: PaddedBatch from data loader
            
        Returns:
            tuple: (loss, num_events)
        """
        tpp_batch = self._prepare_batch(batch)
        loss, num_events = self.seq_encoder.loglike_loss(tpp_batch)
        return loss, num_events
    
    def training_step(self, batch: PaddedBatch, batch_idx: int):
        """Training step."""
        loss, num_events = self._compute_loss(batch)
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_num_events', num_events, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: PaddedBatch, batch_idx: int):
        """Validation step."""
        loss, num_events = self._compute_loss(batch)
        
        # Log metrics
        self.log('valid_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log('valid_num_events', num_events, on_step=False, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        
        if self.hparams.scheduler_type == 'step':
            scheduler = StepLR(
                optimizer,
                step_size=self.hparams.lr_scheduler_step_size,
                gamma=self.hparams.lr_scheduler_gamma
            )
        elif self.hparams.scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.trainer.max_epochs if self.trainer else 10,
                eta_min=self.hparams.lr * 0.01
            )
        else:
            raise ValueError(f"Unknown scheduler type: {self.hparams.scheduler_type}")
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        }
