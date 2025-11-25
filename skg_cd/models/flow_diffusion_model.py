# -*- coding: utf-8 -*-
"""
Defines the neural network architectures for the Knowledge-Graph-enhanced Flow Diffusion model (KGFlow).

This file contains the core components of the model:
- `KGFlowModel`: The main denoising network, composed of a stack of `KGFlowBlock` layers.
- `KGFlowBlock`: A sophisticated residual block that processes and fuses spatial (RGCN),
  temporal (RetNet), and knowledge graph embedding (KGE) information.
- `ColdDiffusionWrapper`: A wrapper that implements the Cold Diffusion training and sampling
  paradigm, which uses a blurring (forward) and denoising (reverse) process.
- Helper modules for positional embeddings, conditioning, and feature fusion.
"""
import math
import logging
from functools import partial
from collections import namedtuple
from argparse import Namespace

import numpy as np
import torch
from torch import nn, einsum
import torch.nn.functional as F

from torch_geometric.data import Data as TorchGeometricData
from torch_geometric.nn import RGCNConv
from einops import rearrange
from tqdm.auto import tqdm

# Gracefully handle the optional torchscale dependency for the temporal encoder.
try:
    from torchscale.architecture.retnet import RetNetDecoder
except ImportError:
    RetNetDecoder = None
    logging.warning("`torchscale` is not installed. The KGFlowModel's temporal encoder (RetNet) will be unavailable.")

from .layers import TransformerEncoderLayer

# --- Constants & Type Definitions ---

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


# --- Helper Functions ---

def exists(x):
    """Checks if a value is not None."""
    return x is not None

def default(val, d):
    """Returns the value if it exists, otherwise returns a default."""
    return val if exists(val) else (d() if callable(d) else d)

def extract(a, t, x_shape):
    """
    Extracts values from tensor 'a' at indices 't' and reshapes for broadcasting.
    This is commonly used in diffusion models to select noise schedule values.
    """
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def gaussian_blur(x: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    """
    Applies a 2D Gaussian blur to a 4D tensor using an efficient depthwise convolution.

    Args:
        x (torch.Tensor): Input tensor of shape (B, H, W, C).
        kernel_size (int): The size of the Gaussian kernel.
        sigma (float): The standard deviation of the Gaussian kernel.

    Returns:
        torch.Tensor: The blurred tensor with the same shape as the input.
    """
    batch_size, n_regions, n_hours, channels = x.shape
    
    # Create a 2D Gaussian kernel
    grid = torch.arange(kernel_size, device=x.device, dtype=torch.float32) - kernel_size // 2
    xx, yy = torch.meshgrid(grid, grid, indexing='ij')
    dist_sq = xx**2 + yy**2
    
    # Ensure sigma is non-zero before squaring
    sigma_sq = max(sigma, 1e-8)**2
    kernel = torch.exp(-dist_sq / (2 * sigma_sq))
    
    # Normalize the kernel to preserve energy, adding epsilon for stability.
    kernel = kernel / (kernel.sum() + 1e-8)
        
    # Reshape kernel for depthwise convolution: (out_channels, in_channels/groups, kH, kW)
    # For depthwise, out_channels = in_channels = groups = `channels`.
    kernel = kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
    
    # Reshape input to standard NCHW format for PyTorch's conv2d
    x_reshaped = x.permute(0, 3, 1, 2)  # (B, C, H, W)
    padding = kernel_size // 2
    
    # Apply depthwise convolution, where each channel is convolved with its own kernel.
    blurred = F.conv2d(x_reshaped, kernel, groups=channels, padding=padding)
    
    # Reshape back to the original (B, H, W, C) format
    return blurred.permute(0, 2, 3, 1)

# --- Neural Network Modules ---

class GuidanceMLP(nn.Module):
    """A simple Multi-Layer Perceptron for predicting a guidance signal from features."""
    def __init__(self, dim_in, dim_out, hidden_dims=[100, 50], use_batchnorm=False, negative_slope=0.01, dropout_rate=0):
        super().__init__()
        all_dims = [dim_in] + hidden_dims
        layers = []
        for i in range(len(all_dims) - 1):
            layers.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(all_dims[i + 1]))
            layers.append(nn.LeakyReLU(negative_slope=negative_slope))
            layers.append(nn.Dropout(p=dropout_rate))
        layers.append(nn.Linear(all_dims[-1], dim_out))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding module for encoding time steps."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class GatedAttentionFusion(nn.Module):
    """
    Fuses multiple feature streams using a gating mechanism inspired by Gated Attention Units.
    The query embedding learns to gate the flow of information from spatial and temporal features.
    """
    def __init__(self, dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim * 2)
        self.value_proj = nn.Linear(dim * 2, dim * 2)
        self.output_proj = nn.Linear(dim * 2, dim)

    def forward(self, query_emb, spatial_feat, temporal_feat):
        st_features = torch.cat([spatial_feat, temporal_feat], dim=-1)
        gates = torch.sigmoid(self.gate_proj(query_emb))
        values = self.value_proj(st_features)
        gated_values = gates * values
        return self.output_proj(gated_values)

class KGFlowBlock(nn.Module):
    """
    The core residual block of the KGFlow model. It intricately processes and fuses
    spatial, temporal, and knowledge graph information for the denoising task.

    The forward pass follows these steps:
    1.  Injects the diffusion time step embedding.
    2.  Processes spatial dependencies using RGCN on a batched graph.
    3.  Processes temporal dependencies using RetNet.
    4.  Fuses spatial, temporal, and KG features using a gated attention mechanism.
    5.  Applies FiLM-style conditioning based on external features.
    6.  Produces residual and skip outputs through a final gated projection.
    """
    def __init__(self, dim, num_relations, num_hours, cond_dim, kg_embedding_dim, model_config):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.kg_embedding_dim = kg_embedding_dim
        
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(model_config['time_dim'], dim * num_hours))
        self.kge_projection = nn.Conv1d(kg_embedding_dim, dim, 1)
        self.conditioner_projection = nn.Conv1d(cond_dim, 2 * dim, 1)

        self.rgcn_layers = nn.ModuleList([
            RGCNConv(dim, dim, num_relations) for _ in range(model_config['num_flowrgcns'])
        ])

        if RetNetDecoder is None:
            raise ImportError("RetNetDecoder from `torchscale` is required for the temporal processor but is not installed.")
        # RetNet's constructor expects an `args` object. We simulate this using Namespace,
        # providing a clean way to pass parameters without a global config object.
        retnet_args = Namespace(**model_config['retnet_params'])
        self.temporal_processor = RetNetDecoder(args=retnet_args)
        
        self.fusion_module = GatedAttentionFusion(dim=dim)
        self.middle_projection = nn.Conv1d(dim, 2 * dim, 1)
        self.output_projection = nn.Conv1d(dim, 2 * dim, 1)

    def forward(self, x, graph_structure, time_embedding, conditioning_signal, kg_embeddings):
        """
        Args:
            x (Tensor): Input tensor of shape (B, N, H, D), where N is num_regions.
            graph_structure (TorchGeometricData): Base graph structure.
            time_embedding (Tensor): Diffusion time step embedding, shape (B, T_dim).
            conditioning_signal (Tensor): External condition, shape (N, C_dim).
            kg_embeddings (Tensor): Knowledge graph embeddings, shape (N, KGE_dim).
        """
        batch_size, num_regions, num_hours, dim = x.shape
        device = x.device
        
        # --- 1. Time Embedding Injection ---
        # Project time embedding and add it to the input, broadcast across all regions.
        time_proj = self.time_mlp(time_embedding.view(batch_size, -1)).view(batch_size, 1, num_hours, dim)
        x = x + time_proj

        # --- 2. Spatial Encoding (RGCN) on a Batched Graph ---
        # To process all graphs in the batch efficiently, we flatten the batch and hour
        # dimensions and construct a single large graph for the RGCN layer.
        num_graphs_in_batch = batch_size * num_hours
        # Input shape: (B, N, H, D) -> (B*H*N, D)
        x_spatial_batched = x.reshape(num_graphs_in_batch * num_regions, dim)

        # The base graph structure (edges) is identical for all graphs in the batch.
        edge_index_base = graph_structure.edge_index.to(device)
        edge_type_base = graph_structure.edge_type.to(device)

        # Create offsets to map nodes in each graph to their unique position in the giant batch graph.
        # e.g., for graph `i`, its nodes are indexed from `i * num_regions`.
        node_offsets = torch.arange(0, num_graphs_in_batch, device=device) * num_regions
        
        # Create a batched edge_index by adding the correct offset to each graph's edges.
        batched_edge_index = torch.cat([edge_index_base + offset for offset in node_offsets], dim=1)
        batched_edge_type = edge_type_base.repeat(num_graphs_in_batch)

        for rgcn_layer in self.rgcn_layers:
             x_spatial_batched = F.relu(rgcn_layer(x_spatial_batched, batched_edge_index, batched_edge_type.long()))
        # Output shape: (B*N, H, D)
        out_spatial = x_spatial_batched.view(batch_size * num_regions, num_hours, -1)

        # --- 3. Temporal Encoding (RetNet) ---
        # Input shape: (B, N, H, D) -> (B*N, H, D)
        out_temporal = x.reshape(batch_size * num_regions, num_hours, -1)
        # RetNetDecoder requires token inputs, which we don't have. We pass dummy tokens
        # and use the `token_embeddings` argument to provide our continuous features directly.
        dummy_tokens = torch.zeros_like(out_temporal[..., 0], dtype=torch.long)
        out_temporal, _ = self.temporal_processor(dummy_tokens, token_embeddings=out_temporal, features_only=True)

        # --- 4. Knowledge Graph Embedding Processing ---
        # Project KG embeddings and repeat them across the time dimension to serve as a query.
        # Input shape: (N, KGE_D) -> (B*N, D, 1) -> (B*N, D, H) -> (B*N, H, D)
        projected_kge = self.kge_projection(kg_embeddings.unsqueeze(0).repeat(batch_size, 1, 1).view(batch_size * num_regions, self.kg_embedding_dim, 1))
        projected_kge = projected_kge.repeat(1, 1, num_hours).permute(0, 2, 1)

        # --- 5. Fusion of Spatial, Temporal, and KG Features ---
        fused_output = self.fusion_module(
            query_emb=projected_kge.reshape(-1, dim),
            spatial_feat=out_spatial.reshape(-1, dim),
            temporal_feat=out_temporal.reshape(-1, dim)
        ).view(batch_size * num_regions, num_hours, dim)

        # --- 6. FiLM-style Conditioning ---
        # Feature-wise Linear Modulation (FiLM) uses a conditioner to predict scale (gamma)
        # and shift (beta) parameters for modulating the fused features.
        cond_reshaped = conditioning_signal.unsqueeze(0).repeat(batch_size, 1, 1).view(batch_size * num_regions, self.cond_dim, 1)
        gamma, beta = self.conditioner_projection(cond_reshaped).chunk(2, dim=1)
        # Apply modulation: (B*N, H, D) -> (B*N, D, H)
        modulated_output = gamma * fused_output.permute(0, 2, 1) + beta
        
        # --- 7. Gated Output for Residual and Skip Connections ---
        # A final gating mechanism processes the modulated output to produce two streams:
        # one for the residual connection and one for the skip connection to the final layers.
        gated_output = self.middle_projection(modulated_output)
        gate, filter_val = torch.chunk(gated_output, 2, dim=1)
        gated_output = torch.sigmoid(gate) * torch.tanh(filter_val)
        
        output_projection = self.output_projection(gated_output)
        residual, skip = torch.chunk(output_projection, 2, dim=1)
        
        # Reshape back to original 4D tensor format
        residual = residual.permute(0, 2, 1).reshape(batch_size, num_regions, num_hours, -1)
        skip = skip.permute(0, 2, 1).reshape(batch_size, num_regions, num_hours, -1)

        # The residual connection is scaled for stability, a common practice in deep residual networks.
        return (x + residual) / math.sqrt(2.0), skip

class KGFlowModel(nn.Module):
    """
    The core denoising network, composed of a stack of KGFlowBlocks.
    This model takes the noisy flow data, time step, and graph information,
    and predicts the denoised flow data.
    """
    def __init__(self, num_regions, num_relations, flow_channels, region_features, kge_pretrained_embeddings, num_hours, model_config):
        super().__init__()
        self.flow_channels = flow_channels
        
        hyperparams = model_config['hyperparams']
        pretrain_cfg = model_config['pretrain']

        dim = hyperparams['dim']
        kg_embedding_dim = kge_pretrained_embeddings.shape[1]
        feature_dim = region_features.shape[1]

        self.kge_embedding = nn.Embedding.from_pretrained(torch.from_numpy(kge_pretrained_embeddings).float(), freeze=pretrain_cfg['freeze_kge'])
        self.region_feature_embedding = nn.Embedding.from_pretrained(torch.from_numpy(region_features).float(), freeze=True)

        # --- Conditioning MLPs ---
        scale_cond_dim = 16 
        self.scale_condition_mlp = nn.Linear(1, scale_cond_dim)
        
        time_dim_internal = num_hours * self.flow_channels
        hyperparams['time_dim'] = time_dim_internal
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(dim), nn.Linear(dim, time_dim_internal), nn.GELU(), nn.Linear(time_dim_internal, time_dim_internal))

        kge_cond_dim = hyperparams['kge_cat_dim']
        self.kge_condition_mlp = nn.Linear(feature_dim, kge_cond_dim)

        # --- Main Network Architecture ---
        input_proj_dim = hyperparams['xt_cat_dim']
        self.input_projection = nn.Conv1d(self.flow_channels, input_proj_dim, 1)

        total_cond_dim = scale_cond_dim + kge_cond_dim
        transformer_dim = input_proj_dim

        # Configure RetNet parameters internally for the KGFlowBlocks
        retnet_defaults = {
            'decoder_embed_dim': transformer_dim, 'decoder_ffn_embed_dim': transformer_dim * 4, 'decoder_layers': hyperparams['num_sas'],
            'dropout': hyperparams['dropout'], 'decoder_retention_heads': hyperparams['num_heads'], 'decoder_value_embed_dim': transformer_dim,
            'attention_dropout': hyperparams['dropout'], 'activation_dropout': hyperparams['dropout'], 'drop_path_rate': 0.0,
            'layernorm_eps': 1e-5, 'multiway': False, 'activation_fn': "relu", 'decoder_normalize_before': True,
            'no_scale_embedding': False, 'layernorm_embedding': False, 'no_output_layer': True, 'vocab_size': -1, 'share_decoder_input_output_embed': False,
            'deepnorm': False, 'subln': False, 'xpos_rel_pos': False, 'moe_freq': 0, 'checkpoint_activations': False,
            'fsdp': False, 'chunkwise_recurrent': False, 'recurrent_chunk_size': 512,
        }
        hyperparams['retnet_params'] = retnet_defaults
        
        self.residual_layers = nn.ModuleList([
            KGFlowBlock(dim=transformer_dim, num_relations=num_relations, num_hours=num_hours, cond_dim=total_cond_dim, kg_embedding_dim=kg_embedding_dim, model_config=hyperparams)
            for _ in range(hyperparams['n_layer'])
        ])

        self.final_projection1 = nn.Conv1d(transformer_dim, transformer_dim, 1)
        self.final_projection2 = nn.Conv1d(transformer_dim, self.flow_channels, 1)

    def forward(self, x_t, region_ids, time, full_graph, subgraph, predicted_scale_condition):
        # (B, D)
        time_embedding = self.time_mlp(time)
        batch_size = x_t.shape[0]

        # --- Prepare Conditioning Signals ---
        # (N, F_dim) -> (N, KGE_C_dim)
        region_features = self.region_feature_embedding(region_ids)
        kge_condition = self.kge_condition_mlp(region_features)
        
        # (1, N, 1, 1) -> (1, N, 1) -> (N, 1) -> (N, Scale_C_dim)
        scale_condition = self.scale_condition_mlp(predicted_scale_condition[0, :, 0, :1])
        # (N, KGE_C_dim + Scale_C_dim)
        full_condition = torch.cat((kge_condition, scale_condition), dim=1)

        # --- Input Projection ---
        # (B, N, H, C) -> (B*N, C, H)
        x = rearrange(x_t, 'b n h c -> (b n) c h')
        x = F.relu(self.input_projection(x))
        # (B*N, D, H) -> (B, N, H, D)
        x = rearrange(x, '(b n) d h -> b n h d', b=batch_size)

        # (N, KGE_dim)
        kge_weights = self.kge_embedding(region_ids)

        # --- Core Denoising Loop ---
        skip_connections = []
        for layer in self.residual_layers:
            x, skip = layer(x, subgraph, time_embedding, full_condition, kge_weights)
            skip_connections.append(skip)

        # Aggregate skip connections, scaled for stability
        out = torch.stack(skip_connections).sum(dim=0) / math.sqrt(len(self.residual_layers))
        
        # --- Output Projection ---
        # (B, N, H, D) -> (B*N, D, H)
        out = rearrange(out, 'b n h d -> (b n) d h')
        out = F.relu(self.final_projection1(out))
        out = self.final_projection2(out)
        # (B*N, C, H) -> (B, N, H, C)
        out = rearrange(out, '(b n) c h -> b n h c', b=batch_size)

        return out

class ColdDiffusionWrapper(nn.Module):
    """
    Implements the Cold Diffusion process for training and sampling.

    Cold Diffusion frames the generative process not as reversing a noising process,
    but as learning to reverse a deterministic degradation process, such as blurring.
    The forward process (`q_sample`) applies Gaussian blur, and the reverse process
    (`p_sample`) uses the neural network to predict the original, un-blurred data.
    """
    def __init__(self, denoise_model, *, guidance_model, data_shape, graph_data, scale_prediction_features, diffusion_config):
        super().__init__()
        self.model = denoise_model
        self.guidance_model = guidance_model
        self.data_shape = data_shape
        self.full_graph, self.training_subgraph, self.validation_subgraph, self.sampling_subgraph = graph_data

        # --- Diffusion Hyperparameters ---
        self.num_timesteps = diffusion_config['timesteps']
        self.sampling_timesteps = diffusion_config.get('sampling_timesteps', self.num_timesteps)
        self.loss_type = diffusion_config['loss_type']
        self.blur_kernel_size = diffusion_config.get('kernel_size', 5)
        self.max_sigma = diffusion_config.get('max_sigma', 5.0)

        self.register_buffer('scale_prediction_features', torch.from_numpy(scale_prediction_features).float())

    def q_sample(self, x_start, t):
        """
        Forward process (degradation): applies Gaussian blur to the data.
        The amount of blur is determined by the time step `t`.
        """
        # Linearly interpolate sigma from 0 to max_sigma based on the timestep
        sigma = (t.float() / self.num_timesteps) * self.max_sigma
        
        blurred_images = []
        for i in range(x_start.shape[0]):
            # At t=0, no blur is applied.
            if t[i].item() == 0:
                blurred = x_start[i:i + 1]
            else:
                blurred = gaussian_blur(x_start[i:i + 1], self.blur_kernel_size, sigma[i].item())
            blurred_images.append(blurred)
        return torch.cat(blurred_images, dim=0)

    def _get_guidance_signal(self, x_shape, region_ids):
        """Computes the guidance signal f_phi using the external guidance MLP."""
        batch_size, num_regions, num_hours, num_channels = x_shape
        features = self.scale_prediction_features[region_ids]
        predicted_scale = self.guidance_model(features)
        # Repeat the guidance signal to match the data dimensions
        return predicted_scale.view(1, num_regions, 1, 1).repeat(batch_size, 1, num_hours, num_channels)

    def _predict_denoised(self, x_t, region_ids, t, mode='train'):
        """
        Calls the core KGFlowModel to predict the original data x_0 from the degraded data x_t.
        """
        guidance_signal = self._get_guidance_signal(x_t.shape, region_ids)
        
        # Select the appropriate graph structure based on the current mode
        if mode == 'train':
            subgraph = self.training_subgraph
        elif mode == 'eval':
            subgraph = self.validation_subgraph
        else: # mode == 'sample'
            subgraph = self.sampling_subgraph

        device = x_t.device
        subgraph_on_device = subgraph.to(device)
        full_graph_on_device = self.full_graph.to(device)

        return self.model(x_t, region_ids, t, full_graph_on_device, subgraph_on_device, guidance_signal)

    @torch.no_grad()
    def p_sample(self, x_t, region_ids, t):
        """Performs a single step in the reverse (denoising) process."""
        batched_times = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        # The model directly predicts x_0, which is the output for this step.
        return self._predict_denoised(x_t, region_ids, batched_times, mode='sample')

    @torch.no_grad()
    def p_sample_loop(self, sampling_region_ids, shape):
        """Executes the full reverse sampling loop to generate a new sample from scratch."""
        batch_size, device = shape[0], next(self.model.parameters()).device
        
        # Start from a fully degraded state (a black image, or zeros).
        # This represents the maximum entropy state at T.
        x_T = torch.zeros(shape, device=device)
        
        # Apply maximum blur to get the starting point for the reverse process.
        x_t = self.q_sample(x_T, torch.full((batch_size,), self.num_timesteps - 1, device=device))

        for t in tqdm(reversed(range(0, self.num_timesteps)), desc='Cold Diffusion Sampling', total=self.num_timesteps):
            x_t = self.p_sample(x_t, sampling_region_ids, t)
        
        # The final output after the loop is the fully denoised/de-blurred data.
        return x_t

    @torch.no_grad()
    def sample(self, sampling_region_ids, batch_size=16):
        """Public method to generate samples from the model."""
        num_regions = len(sampling_region_ids)
        shape = (batch_size, num_regions, self.data_shape[1], self.data_shape[2])
        return self.p_sample_loop(sampling_region_ids, shape)

    @property
    def loss_fn(self):
        """Selects the loss function based on the configuration."""
        return F.l1_loss if self.loss_type == 'l1' else F.mse_loss

    def p_losses(self, x_start, region_ids, t, mode='train'):
        """Calculates the loss for a given batch during training or validation."""
        # 1. Apply forward process (blurring)
        x_t = self.q_sample(x_start, t)
        # 2. Predict the original data from the blurred version
        x_0_pred = self._predict_denoised(x_t, region_ids, t, mode=mode)
        # 3. Calculate the loss between the prediction and the ground truth
        return self.loss_fn(x_0_pred, x_start)

    def forward(self, x_start, region_ids, mode='train'):
        """The main forward pass for a training or validation step."""
        batch_size = x_start.shape[0]
        device = x_start.device
        # For each item in the batch, sample a random time step t
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device).long()
        # Calculate and return the loss for this batch and time steps.
        return self.p_losses(x_start, region_ids, t, mode=mode)
