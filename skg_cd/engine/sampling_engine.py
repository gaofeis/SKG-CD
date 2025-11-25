# -*- coding: utf-8 -*-
"""
Standalone sampling script for the KGFlow model.

This script loads a trained KGFlow model from a checkpoint and generates a
specified number of crowd flow samples. It is designed to be run after
a model has been successfully trained and a checkpoint file (e.g., 'best_model.pth')
has been saved.
"""
import argparse
import yaml
import os
import numpy as np
import torch
import logging

from skg_cd.datasets.flow_dataset import FlowDataset
from skg_cd.models.flow_diffusion_model import GuidanceMLP, KGFlowModel, ColdDiffusionWrapper
from torch_geometric.data import Data as TorchGeometricData

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class SamplingEngine:
    """
    Orchestrates the process of generating samples from a trained KGFlow model.
    """
    def __init__(self, config_path: str, checkpoint_path: str, device: str):
        """
        Initializes the SamplingEngine.

        Args:
            config_path (str): Path to the main YAML configuration file used during training.
            checkpoint_path (str): Path to the trained model checkpoint (.pth file).
            device (str): The device to run sampling on (e.g., 'cuda:0' or 'cpu').
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device)
        
        logging.info(f"Using device: {self.device}")

        # Load dataset to get necessary metadata for model construction
        self.dataset = FlowDataset(data_dir=self.config['dataset']['data_dir'])
        logging.info("Dataset metadata loaded successfully.")

    def _build_graphs(self) -> tuple[TorchGeometricData, TorchGeometricData, TorchGeometricData]:
        """Builds and returns the PyG graph structures for the KG."""
        full_graph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.kg_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.kg_triples)[:, 1], dtype=torch.int)
        )
        training_subgraph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.training_subgraph_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.training_subgraph_triples)[:, 1], dtype=torch.int)
        )
        sampling_subgraph = TorchGeometricData(
            edge_index=torch.tensor(np.array(self.dataset.sampling_subgraph_triples)[:, [0, 2]].T, dtype=torch.long),
            edge_type=torch.tensor(np.array(self.dataset.sampling_subgraph_triples)[:, 1], dtype=torch.int)
        )
        return full_graph, training_subgraph, sampling_subgraph

    def _build_model(self) -> ColdDiffusionWrapper:
        """
        Builds the complete ColdDiffusionWrapper model from the configuration.
        """
        logging.info("Building model architecture from configuration...")
        model_cfg = self.config['model']
        diffusion_cfg = self.config['diffusion']

        guidance_dim_in = self.dataset.region_features.shape[1]
        guidance_model = GuidanceMLP(dim_in=guidance_dim_in, dim_out=1)

        denoise_model = KGFlowModel(
            num_regions=self.dataset.num_regions,
            num_relations=len(self.dataset.rel2id),
            flow_channels=self.dataset.flow_data.shape[-1],
            region_features=self.dataset.region_features,
            kge_pretrained_embeddings=self.dataset.pretrained_entity_embeddings,
            num_hours=self.dataset.flow_data.shape[2],
            model_config=model_cfg
        )

        full_graph, training_subgraph, sampling_subgraph = self._build_graphs()
        data_shape = (self.dataset.num_regions, self.dataset.flow_data.shape[2], self.dataset.flow_data.shape[-1])

        diffusion_wrapper = ColdDiffusionWrapper(
            denoise_model=denoise_model,
            guidance_model=guidance_model,
            data_shape=data_shape,
            graph_data=(full_graph, training_subgraph, sampling_subgraph),
            scale_prediction_features=self.dataset.flow_scale_prediction_features,
            diffusion_config=diffusion_cfg
        )
        return diffusion_wrapper

    def generate_samples(self, num_samples: int, output_path: str):
        """
        Loads the trained model, generates samples, and saves them to a file.

        Args:
            num_samples (int): The number of flow samples to generate.
            output_path (str): Path to save the generated samples (.npz file).
        """
        model = self._build_model()
        
        logging.info(f"Loading trained weights from: {self.checkpoint_path}")
        model.load_state_dict(torch.load(self.checkpoint_path, map_location='cpu'))
        model.to(self.device)
        model.eval()

        sampling_region_ids = torch.tensor(self.dataset.sampling_region_ids, dtype=torch.long, device=self.device)
        
        logging.info(f"Generating {num_samples} samples...")
        with torch.no_grad():
            sampled_flow = model.sample(sampling_region_ids, batch_size=num_samples)
        
        sampled_flow_np = sampled_flow.detach().cpu().numpy()
        
        # Ensure the output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        logging.info(f"Saving {sampled_flow_np.shape[0]} samples to: {output_path}")
        np.savez(output_path, samples=sampled_flow_np)
        logging.info("Sampling complete.")


def main():
    """Main entry point for the sampling script."""
    parser = argparse.ArgumentParser(description="Generate samples from a trained KGFlow model.")
    parser.add_argument('--config', type=str, required=True, help='Path to the training YAML configuration file.')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the trained model checkpoint (.pth file).')
    parser.add_argument('--output', type=str, required=True, help='Path to save the output .npz file.')
    parser.add_argument('--num_samples', type=int, default=16, help='Number of samples to generate.')
    parser.add_argument('--device', type=str, default='cuda:0', help="Device to use for sampling (e.g., 'cuda:0' or 'cpu').")
    
    args = parser.parse_args()

    try:
        engine = SamplingEngine(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device
        )
        engine.generate_samples(
            num_samples=args.num_samples,
            output_path=args.output
        )
    except FileNotFoundError as e:
        logging.error(e)
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == '__main__':
    main()
