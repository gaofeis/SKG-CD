# -*- coding: utf-8 -*-
"""
Implements the main training engine for the Knowledge-Graph-enhanced Flow Diffusion model.

This module orchestrates the entire training pipeline using Hugging Face Accelerate.
The process involves two main phases:
1. Pre-training a simple guidance MLP to predict flow statistics.
2. Training the main diffusion model, using the pre-trained guidance model and a
   dedicated validation loop to control learning rate and early stopping.
"""
import time
import numpy as np
import os
from tqdm import tqdm
import logging
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data as TorchGeometricData
from sklearn import metrics
import mlflow
from accelerate import Accelerator

from skg_cd.models.flow_diffusion_model import GuidanceMLP, KGFlowModel, ColdDiffusionWrapper

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class _GuidanceDataset(Dataset):
    """A private Dataset for training the guidance model."""
    def __init__(self, features: torch.Tensor, targets: torch.Tensor):
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict:
        return {"x": self.features[idx], "y": self.targets[idx]}


class TrainingEngine:
    """
    Orchestrates the training process for the KGFlow diffusion model using Accelerate.

    This engine manages model initialization, data loading, a two-phase training
    process (guidance pre-training and main diffusion training), a validation-driven
    main training loop, checkpointing, and logging.
    """
    def __init__(self, config: dict, dataset, accelerator: Accelerator):
        self.config = config
        self.dataset = dataset
        self.accelerator = accelerator
        self.run_output_dir = config['run']['run_output_dir']

        # Unpack configs for easier access
        self.train_cfg = self.config['train']
        self.model_cfg = self.config['model']
        self.diffusion_cfg = self.config['diffusion']

        # Initialize attributes that will be populated by setup methods
        self.guidance_model: nn.Module = None
        self.diffusion_wrapper: nn.Module = None
        self.guidance_optimizer: Optimizer = None
        self.diffusion_optimizer: Optimizer = None
        self.diffusion_lr_scheduler: ReduceLROnPlateau = None
        self.guidance_train_loader: DataLoader = None
        self.guidance_val_loader: DataLoader = None
        self.main_train_loader: DataLoader = None
        self.main_val_loader: DataLoader = None
        self.training_region_ids: torch.Tensor = None
        self.validation_region_ids: torch.Tensor = None
        self.sampling_region_ids: torch.Tensor = None

    def _log(self, message: str, level: str = "info"):
        """Logs a message on the main process only."""
        if self.accelerator.is_main_process:
            if level == "info":
                logging.info(message)
            elif level == "warning":
                logging.warning(message)

    def _build_graphs(self) -> tuple[TorchGeometricData, TorchGeometricData, TorchGeometricData, TorchGeometricData]:
        """Builds and returns the PyG graph structures for the KG."""
        full_graph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.kg_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.kg_triples)[:, 1], dtype=torch.int)
        )
        training_subgraph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.training_subgraph_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.training_subgraph_triples)[:, 1], dtype=torch.int)
        )
        validation_subgraph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.validation_subgraph_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.validation_subgraph_triples)[:, 1], dtype=torch.int)
        )
        sampling_subgraph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.sampling_subgraph_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.sampling_subgraph_triples)[:, 1], dtype=torch.int)
        )
        return full_graph, training_subgraph, validation_subgraph, sampling_subgraph

    def _setup_models_and_optimizers(self):
        """Initializes all models, optimizers, and schedulers."""
        self._log("Initializing models and optimizers...")

        # --- Model Initialization ---
        guidance_dim_in = self.dataset.region_features.shape[1]
        self.guidance_model = GuidanceMLP(dim_in=guidance_dim_in, dim_out=1)

        denoise_model = KGFlowModel(
            num_regions=self.dataset.num_regions,
            num_relations=len(self.dataset.rel2id),
            flow_channels=self.dataset.flow_data.shape[-1],
            region_features=self.dataset.region_features,
            kge_pretrained_embeddings=self.dataset.pretrained_entity_embeddings,
            num_hours=self.dataset.flow_data.shape[2],
            model_config=self.model_cfg
        )

        full_graph, training_subgraph, validation_subgraph, sampling_subgraph = self._build_graphs()
        data_shape = (self.dataset.num_regions, self.dataset.flow_data.shape[2], self.dataset.flow_data.shape[-1])

        self.diffusion_wrapper = ColdDiffusionWrapper(
            denoise_model=denoise_model, guidance_model=self.guidance_model, data_shape=data_shape,
            graph_data=(full_graph, training_subgraph, validation_subgraph, sampling_subgraph),
            scale_prediction_features=self.dataset.flow_scale_prediction_features,
            diffusion_config=self.diffusion_cfg
        )

        # --- Optimizer and Scheduler Initialization ---
        guidance_cfg = self.train_cfg['guidance_model']
        self.guidance_optimizer = torch.optim.Adam(
            self.guidance_model.parameters(),
            lr=guidance_cfg['lr'],
            weight_decay=guidance_cfg.get('weight_decay', 0)
        )

        diffusion_cfg = self.train_cfg['diffusion_model']
        self.diffusion_optimizer = torch.optim.Adam(
            self.diffusion_wrapper.parameters(),
            lr=diffusion_cfg['lr'],
            weight_decay=diffusion_cfg.get('weight_decay', 0)
        )

        self.diffusion_lr_scheduler = ReduceLROnPlateau(
            self.diffusion_optimizer,
            mode='min',
            factor=self.train_cfg['lr_scheduler']['factor'],
            patience=self.train_cfg['lr_scheduler']['patience']
        )

    def _setup_dataloaders(self):
        """Initializes all datasets and dataloaders."""
        self._log("Initializing datasets and dataloaders...")
        
        self.training_region_ids = torch.tensor(self.dataset.training_region_ids, dtype=torch.long)
        self.validation_region_ids = torch.tensor(self.dataset.validation_region_ids, dtype=torch.long) # Assumes validation_region_ids exists
        self.sampling_region_ids = torch.tensor(self.dataset.sampling_region_ids, dtype=torch.long)
        
        guidance_features = torch.tensor([x[0] for x in self.dataset.flow_scale_prediction_dataset], dtype=torch.float)
        guidance_targets = torch.tensor([x[1] for x in self.dataset.flow_scale_prediction_dataset], dtype=torch.float)

        self.guidance_train_loader = DataLoader(_GuidanceDataset(guidance_features[self.training_region_ids], guidance_targets[self.training_region_ids]), batch_size=64, shuffle=True)
        self.guidance_val_loader = DataLoader(_GuidanceDataset(guidance_features[self.validation_region_ids], guidance_targets[self.validation_region_ids]), batch_size=64, shuffle=False)

        main_train_data = torch.tensor(self.dataset.flow_data, dtype=torch.float)[:, self.training_region_ids, :, :]
        main_val_data = torch.tensor(self.dataset.flow_data, dtype=torch.float)[:, self.validation_region_ids, :, :]

        self.main_train_loader = DataLoader(main_train_data, batch_size=self.train_cfg['batch_size'], shuffle=True)
        self.main_val_loader = DataLoader(main_val_data, batch_size=self.train_cfg['batch_size'], shuffle=False)

    def _prepare_with_accelerate(self):
        """Prepares all components with Accelerate in separate steps to isolate potential issues."""
        self._log("Preparing models with Accelerate...")
        self.diffusion_wrapper, self.guidance_model = self.accelerator.prepare(
            self.diffusion_wrapper, self.guidance_model
        )
        
        self._log("Preparing optimizers with Accelerate...")
        self.diffusion_optimizer, self.guidance_optimizer = self.accelerator.prepare(
            self.diffusion_optimizer, self.guidance_optimizer
        )
        
        self._log("Preparing dataloaders with Accelerate...")
        self.main_train_loader, self.main_val_loader, self.guidance_train_loader, self.guidance_val_loader = self.accelerator.prepare(
            self.main_train_loader, self.main_val_loader, self.guidance_train_loader, self.guidance_val_loader
        )

    def _train_guidance_epoch(self) -> float:
        """Trains the guidance model for one epoch."""
        self.guidance_model.train()
        losses = []
        for batch in self.guidance_train_loader:
            feature_batch, target_batch = batch['x'], batch['y']
            predictions = self.guidance_model(feature_batch)
            loss = nn.MSELoss()(predictions, target_batch.view(predictions.shape))
            
            self.guidance_optimizer.zero_grad()
            self.accelerator.backward(loss)
            self.guidance_optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    @torch.no_grad()
    def _evaluate_guidance_model(self) -> dict:
        """Evaluates the guidance model on the validation set."""
        y_true, y_pred = [], []
        self.guidance_model.eval()
        for batch in self.guidance_val_loader:
            feature_batch, target_batch = batch['x'], batch['y']
            predictions = self.guidance_model(feature_batch).view(-1)
            
            min_flow, max_flow = self.dataset.min_flow, self.dataset.max_flow
            target_rescaled = (target_batch * (max_flow - min_flow) + min_flow + max_flow) / 2
            pred_rescaled = (predictions * (max_flow - min_flow) + min_flow + max_flow) / 2

            y_true.extend(target_rescaled.cpu().numpy().tolist())
            y_pred.extend(pred_rescaled.cpu().numpy().tolist())

        y_true, y_pred = np.array(y_true), np.array(y_pred)
        return {
            'rmse': np.sqrt(metrics.mean_squared_error(y_true, y_pred)),
            'mae': metrics.mean_absolute_error(y_true, y_pred),
            'r2': metrics.r2_score(y_true, y_pred)
        }

    def _pretrain_guidance_model(self):
        """Runs the pre-training phase for the guidance model."""
        self._log("\n" + "="*25 + " Phase 1: Pre-training Guidance Model " + "="*25)
        pretrain_epochs = self.train_cfg['guidance_model']['pretrain_epochs']
        for epoch in range(1, pretrain_epochs + 1):
            loss = self._train_guidance_epoch()
            if (epoch % 5 == 0 or epoch == pretrain_epochs):
                self._log(f"Guidance Pre-train Epoch {epoch}: Loss={loss:.4f}")
                if self.accelerator.is_main_process:
                    val_metrics = self._evaluate_guidance_model()
                    self._log(f"  [Validation] " + ", ".join([f"{k.upper()}: {v:.3f}" for k, v in val_metrics.items()]))
                    mlflow.log_metrics({f'pretrain_guidance_val_{k}': v for k, v in val_metrics.items()}, step=epoch)
                    mlflow.log_metric('pretrain_guidance_loss', loss, step=epoch)

    def _train_diffusion_epoch(self) -> float:
        """Trains the main diffusion model for one epoch."""
        self.diffusion_wrapper.train()
        epoch_losses = []
        pbar = tqdm(self.main_train_loader, desc=f"Diffusion Training", disable=not self.accelerator.is_main_process)
        for data_batch in pbar:
            self.diffusion_optimizer.zero_grad()
            loss = self.diffusion_wrapper(data_batch, self.training_region_ids.to(self.accelerator.device), mode='train')
            self.accelerator.backward(loss)
            torch.nn.utils.clip_grad_norm_(self.diffusion_wrapper.parameters(), 1.0)
            self.diffusion_optimizer.step()
            epoch_losses.append(self.accelerator.gather(loss).mean().item())
            pbar.set_postfix(loss=np.mean(epoch_losses))
        return np.mean(epoch_losses)

    @torch.no_grad()
    def _evaluate_diffusion_epoch(self) -> float:
        """Evaluates the main diffusion model on the validation set."""
        self.diffusion_wrapper.eval()
        epoch_losses = []
        pbar = tqdm(self.main_val_loader, desc=f"Diffusion Validation", disable=not self.accelerator.is_main_process)
        for data_batch in pbar:
            loss = self.diffusion_wrapper(data_batch, self.validation_region_ids.to(self.accelerator.device), mode='eval')
            epoch_losses.append(self.accelerator.gather(loss).mean().item())
            pbar.set_postfix(val_loss=np.mean(epoch_losses))
        return np.mean(epoch_losses)

    def _execute_main_loop(self):
        """Runs the main, validation-driven training loop for the diffusion model."""
        self._log("\n" + "="*25 + " Phase 2: Main Diffusion Model Training " + "="*25)
        patience_counter = 0
        best_val_loss = float('inf')

        for epoch in range(1, self.train_cfg['epochs'] + 1):
            self._log(f'\n=============== Epoch {epoch}/{self.train_cfg["epochs"]} ===============')
            epoch_start_time = time.time()
            
            train_loss = self._train_diffusion_epoch()
            val_loss = self._evaluate_diffusion_epoch()
            
            # Main process handles logging, checkpointing, and LR scheduling
            if self.accelerator.is_main_process:
                epoch_time = time.time() - epoch_start_time
                current_lr = self.diffusion_optimizer.param_groups[0]['lr']
                self._log(f'Epoch {epoch} Summary:')
                self._log(f'  -> Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}, Time: {epoch_time:.2f}s')
                mlflow.log_metrics({'epoch_time': epoch_time, 'train_loss': train_loss, 'val_loss': val_loss, 'learning_rate': current_lr}, step=epoch)

                self.diffusion_lr_scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    self._log(f"  -> Validation loss improved to {best_val_loss:.4f}. Saving best model.")
                    self.accelerator.wait_for_everyone()
                    unwrapped_model = self.accelerator.unwrap_model(self.diffusion_wrapper)
                    self.accelerator.save(unwrapped_model.state_dict(), os.path.join(self.run_output_dir, "best_model.pth"))
                else:
                    patience_counter += 1
                    self._log(f"  -> Validation loss did not improve. Patience: {patience_counter}/{self.train_cfg['patience']}")

                if patience_counter >= self.train_cfg['patience']:
                    self._log("\n--- Early stopping triggered! ---")
                    return # Exit the main loop

            self.accelerator.wait_for_everyone()

    def run(self):
        """The main entry point for the training engine."""
        total_start_time = time.time()
        
        # --- 1. Setup Phase ---
        self._setup_models_and_optimizers()
        self._setup_dataloaders()
        self._prepare_with_accelerate()
        
        # --- 2. Guidance Model Pre-training ---
        self._pretrain_guidance_model()

        # --- 3. Main Training Loop ---
        self._execute_main_loop()

        # --- 4. Final Saving and Sampling (on main process) ---
        if self.accelerator.is_main_process:
            self._log("\n" + "="*25 + " Phase 3: Finalizing Run " + "="*25)

            # Unwrap the model once for final operations
            unwrapped_model = self.accelerator.unwrap_model(self.diffusion_wrapper)

            # Load best model checkpoint into the unwrapped model
            best_model_path = os.path.join(self.run_output_dir, "best_model.pth")
            if os.path.exists(best_model_path):
                state_dict = torch.load(best_model_path, map_location=self.accelerator.device)
                unwrapped_model.load_state_dict(state_dict)
                self._log("Loaded best model checkpoint for final sampling.")

            # Perform sampling with the unwrapped, evaluated model
            unwrapped_model.eval()
            with torch.no_grad():
                sampled_flow = unwrapped_model.sample(
                    self.sampling_region_ids.to(self.accelerator.device),
                    batch_size=self.diffusion_cfg['sampling']['num_samples']
                )

            # Save final artifacts
            np.savez(os.path.join(self.run_output_dir, 'final_samples.npz'), samples=sampled_flow.detach().cpu().numpy())
            self.accelerator.save(unwrapped_model.state_dict(), os.path.join(self.run_output_dir, "final_model.pth"))
            self._log("Final model and generated samples saved.")

            total_time = time.time() - total_start_time
            self._log(f"\nTotal training time: {total_time:.2f} seconds")
            with open(os.path.join(self.run_output_dir, 'total_train_time.txt'), 'a', encoding='utf-8') as f:
                f.write(f"{total_time:.2f} seconds\n")

        self.accelerator.wait_for_everyone()
