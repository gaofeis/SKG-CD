# -*- coding: utf-8 -*-
"""
Implements the training and evaluation engine for the TuckER model pre-training phase.

This module encapsulates the entire pre-training workflow, including data batching,
the training loop, model optimization, multi-GPU handling, evaluation against
standard KGE metrics (MRR, Hits@k), and logging to MLflow.
"""
import numpy as np
import torch
from torch import nn
import time
from collections import defaultdict
from torch.optim.lr_scheduler import ExponentialLR
import mlflow
import os
from tqdm import tqdm
import logging

from skg_cd.models.tucker import TuckERModel

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class PretrainEngine:
    """
    Manages the pre-training and evaluation process for the TuckER KGE model.

    This engine handles the training loop, optimization, evaluation (MRR, Hits@k),
    and artifact saving. It supports multi-GPU training via `torch.nn.DataParallel`.
    """
    def __init__(self, config: dict, dataset, device: torch.device, gpu_ids: list):
        """
        Initializes the PretrainEngine.

        Args:
            config: The configuration dictionary for the run.
            dataset: The pre-training dataset instance with KG data.
            device: The primary device for training.
            gpu_ids: A list of GPU IDs to use for DataParallel.
        """
        self.config = config
        self.dataset = dataset
        self.device = device
        self.gpu_ids = gpu_ids
        self.use_multi_gpu = len(self.gpu_ids) > 1

        # --- Training Parameters ---
        train_cfg = self.config['training']
        self.learning_rate = train_cfg['lr']
        self.batch_size = train_cfg['batch_size']
        self.decay_rate = train_cfg.get('decay_rate')
        self.num_iterations = train_cfg['num_iterations']
        self.output_path = self.config['dataset']['output_path']
        
        # --- Model Parameters ---
        model_cfg = self.config['model']
        self.embedding_dim = model_cfg['embedding_dim']
        
        # --- Model, Optimizer, and Data ---
        self.model = self._build_model()
        self.optimizer = torch.optim.Adam(self._unwrapped_model.parameters(), lr=self.learning_rate)
        self.scheduler = ExponentialLR(self.optimizer, self.decay_rate) if self.decay_rate else None
        
        logging.info("Preparing training and testing data...")
        self.train_vocab = self._get_er_vocabulary(self.dataset.kg_data)
        self.train_pairs = torch.tensor(list(self.train_vocab.keys()), dtype=torch.long, device=self.device)
        
        self.test_vocab = self._get_er_vocabulary(self.dataset.test_data)
        self.test_pairs = torch.tensor(list(self.test_vocab.keys()), dtype=torch.long, device=self.device)
        logging.info(f"Data prepared: {len(self.train_pairs)} training pairs, {len(self.test_pairs)} testing pairs.")

    @property
    def _unwrapped_model(self) -> TuckERModel:
        """Returns the underlying model, handling nn.DataParallel wrapper."""
        return self.model.module if self.use_multi_gpu else self.model

    def _build_model(self) -> nn.Module:
        """Initializes and returns the TuckER model."""
        logging.info('Building TuckER model...')
        hyperparams = self.config['model']['hyperparams']
        model = TuckERModel(
            num_entities=self.dataset.num_entities,
            num_relations=self.dataset.num_relations,
            embedding_dim=self.embedding_dim,
            input_dropout=hyperparams['dropout_in'],
            hidden_dropout1=hyperparams['dropout_h1'],
            hidden_dropout2=hyperparams['dropout_h2'],
            device=self.device
        )
        if self.use_multi_gpu:
            logging.info(f"Using DataParallel for {len(self.gpu_ids)} GPUs.")
            model = nn.DataParallel(model, device_ids=self.gpu_ids)
        model.to(self.device)
        return model

    def _get_er_vocabulary(self, data: list) -> defaultdict:
        """Creates a vocabulary mapping (head, relation) pairs to a list of true tail entities."""
        er_vocab = defaultdict(list)
        for h, r, t in data:
            er_vocab[(h, r)].append(t)
        return er_vocab

    def _get_batch(self, pairs: torch.Tensor, vocab: defaultdict, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Generates a batch of (h, r) pairs and their corresponding multi-hot target vectors."""
        hr_pairs_batch = pairs[idx:idx + self.batch_size]
        targets = torch.zeros((len(hr_pairs_batch), self.dataset.num_entities), device=self.device)
        for i, (h, r) in enumerate(hr_pairs_batch):
            tails = vocab.get((h.item(), r.item()), [])
            if tails:
                targets[i, tails] = 1.0
        return hr_pairs_batch, targets

    def _train_epoch(self, epoch: int) -> float:
        """Runs a single training epoch."""
        self.model.train()
        epoch_losses = []
        
        # Shuffle training data
        perm = torch.randperm(self.train_pairs.size(0))
        shuffled_train_pairs = self.train_pairs[perm]

        pbar = tqdm(range(0, len(shuffled_train_pairs), self.batch_size), desc=f"Training Epoch {epoch}")
        for i in pbar:
            data_batch, targets = self._get_batch(shuffled_train_pairs, self.train_vocab, i)
            h_indices, r_indices = data_batch[:, 0], data_batch[:, 1]

            self.optimizer.zero_grad()
            predictions = self.model(h_indices, r_indices)
            
            loss = self._unwrapped_model.loss(predictions, targets)
            if self.use_multi_gpu:
                loss = loss.mean()
            
            loss.backward()
            self.optimizer.step()
            epoch_losses.append(loss.item())
            pbar.set_postfix({'loss': np.mean(epoch_losses)})

        if self.scheduler:
            self.scheduler.step()
        
        return np.mean(epoch_losses)

    @torch.no_grad()
    def _evaluate(self, epoch: int) -> dict:
        """Runs evaluation on the test set and returns key metrics."""
        self.model.eval()
        hits = defaultdict(list)
        ranks = []

        pbar = tqdm(range(0, len(self.test_pairs), self.batch_size), desc=f"Evaluating Epoch {epoch}")
        for i in pbar:
            data_batch, targets = self._get_batch(self.test_pairs, self.test_vocab, i)
            h_indices, r_indices = data_batch[:, 0], data_batch[:, 1]
            
            predictions = self.model(h_indices, r_indices)

            # Mask out true tails from training set to avoid penalizing for them
            # This is a standard practice in KGE evaluation.
            for j, (h, r) in enumerate(data_batch):
                train_tails = self.train_vocab.get((h.item(), r.item()), [])
                if train_tails:
                    predictions[j, train_tails] = -np.inf

            # Sort predictions and get rank of true tails
            _, sorted_indices = torch.sort(predictions, dim=1, descending=True)
            for j, (h, r) in enumerate(data_batch):
                true_tails = self.test_vocab.get((h.item(), r.item()), [])
                if not true_tails: continue
                
                # Find the rank of the first true tail
                rank = (sorted_indices[j] == true_tails[0]).nonzero(as_tuple=True)[0].item() + 1
                ranks.append(rank)

                for k in [1, 3, 10]:
                    hits[k].append(1.0 if rank <= k else 0.0)
        
        metrics = {'mrr': np.mean([1.0 / r for r in ranks])}
        for k_val in [1, 3, 10]:
            metrics[f'hits_at_{k_val}'] = np.mean(hits[k_val])
        
        return metrics

    def run(self):
        """Executes the main training and evaluation loop."""
        logging.info("Starting TuckER pre-training...")
        for epoch in range(1, self.num_iterations + 1):
            logging.info(f'\n=============== Epoch {epoch}/{self.num_iterations} ===============')
            start_time = time.time()
            
            avg_loss = self._train_epoch(epoch)
            
            train_time = time.time() - start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            logging.info(f'Epoch {epoch} training finished in {train_time:.2f}s. Average Loss: {avg_loss:.6f}, LR: {current_lr:.6f}')
            
            # --- Evaluation ---
            eval_metrics = self._evaluate(epoch)
            logging.info(f"Evaluation Metrics: MRR={eval_metrics['mrr']:.4f}, Hits@10={eval_metrics['hits_at_10']:.4f}")

            # --- MLflow Logging ---
            metrics_to_log = {
                'train_time': train_time, 
                'loss': avg_loss, 
                'learning_rate': current_lr,
                **eval_metrics
            }
            mlflow.log_metrics(metrics_to_log, step=epoch)

        # --- Save Final Artifacts ---
        logging.info("\nPre-training finished. Saving final entity embeddings...")
        entity_embeddings = self._unwrapped_model.entity_embedding.weight.detach().cpu().numpy()
        
        os.makedirs(self.output_path, exist_ok=True)
        save_path = os.path.join(self.output_path, 'pretrained_entity_embeddings.npz')
        np.savez(save_path, entity_embeddings=entity_embeddings)
        
        logging.info(f"Embeddings saved to {save_path}")

