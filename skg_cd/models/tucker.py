# -*- coding: utf-8 -*-
"""
An implementation of the TuckER model for knowledge graph completion, a powerful
and expressive tensor factorization method.
"""
import torch
from torch.nn.init import xavier_normal_
import torch.nn as nn


class TuckERModel(torch.nn.Module):
    """
    An implementation of the TuckER model from the paper:
    "TuckER: Tensor Factorization for Knowledge Graph Completion".

    TuckER models the knowledge graph as a 3D binary tensor and represents the
    completion task as a Tucker decomposition. The score for a triple (h, r, t) is
    computed via a core tensor W and three embedding matrices (for entities,
    relations, and entities respectively). This is efficiently computed as a
    multi-linear product:
    score(h, r, t) = h * (W x_r R) * t^T

    Args:
        num_entities (int): The total number of entities in the graph.
        num_relations (int): The total number of relations in the graph.
        embedding_dim (int): The dimension for both entity and relation embeddings.
        input_dropout (float): Dropout rate for the input layer (embeddings).
        hidden_dropout1 (float): Dropout rate after the first multi-linear product.
        hidden_dropout2 (float): Dropout rate after the second multi-linear product.
        device (torch.device): The device (e.g., 'cpu' or 'cuda') to run the model on.
    """
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int,
                 input_dropout: float, hidden_dropout1: float, hidden_dropout2: float, device: torch.device):
        super().__init__()
        
        self.device = device
        self.entity_embedding = torch.nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = torch.nn.Embedding(num_relations, embedding_dim)
        
        # The core tensor W is the central component of the TuckER model.
        self.core_tensor = torch.nn.Parameter(torch.empty(embedding_dim, embedding_dim, embedding_dim, device=self.device))
        
        self.init_weights()

        self.input_dropout = torch.nn.Dropout(input_dropout)
        self.hidden_dropout1 = torch.nn.Dropout(hidden_dropout1)
        self.hidden_dropout2 = torch.nn.Dropout(hidden_dropout2)
        
        # For multi-label classification (1-N scoring), BCEWithLogitsLoss is the standard loss function.
        self.loss = torch.nn.BCEWithLogitsLoss()

        self.bn0 = torch.nn.BatchNorm1d(embedding_dim)
        self.bn1 = torch.nn.BatchNorm1d(embedding_dim)

    def init_weights(self):
        """Initializes embeddings and the core tensor using Xavier normal initialization."""
        xavier_normal_(self.entity_embedding.weight.data)
        xavier_normal_(self.relation_embedding.weight.data)
        xavier_normal_(self.core_tensor.data)

    def forward(self, head_indices: torch.Tensor, relation_indices: torch.Tensor) -> torch.Tensor:
        """
        Computes scores for all possible tails for given (head, relation) pairs (1-N scoring).

        This implements the TuckER scoring function efficiently for batch processing.

        Args:
            head_indices (torch.Tensor): A tensor of indices for head entities.
            relation_indices (torch.Tensor): A tensor of indices for relations.

        Shapes:
            - head_indices: `(batch_size,)`
            - relation_indices: `(batch_size,)`
            - Returns: A tensor of scores. `(batch_size, num_entities)`.
        """
        # Shape: (batch_size, embedding_dim)
        head_embeds = self.entity_embedding(head_indices)
        
        # --- Regularization Block 1 ---
        x = self.bn0(head_embeds)
        x = self.input_dropout(x)
        # Shape: (batch_size, 1, embedding_dim)
        x = x.view(-1, 1, head_embeds.size(1))

        # Shape: (batch_size, embedding_dim)
        relation_embeds = self.relation_embedding(relation_indices)
        
        # --- First Multi-Linear Product ---
        # Project the core tensor W with the relation embedding to get W_r.
        # W shape: (D, D, D), relation_embeds shape: (B, D)
        # W_r shape: (B, D*D) -> (B, D, D)
        W_r = torch.mm(relation_embeds, self.core_tensor.view(relation_embeds.size(1), -1))
        W_r = W_r.view(-1, head_embeds.size(1), head_embeds.size(1))
        W_r = self.hidden_dropout1(W_r)

        # Multi-linear product: h * W_r
        # Shape: (B, 1, D) bmm (B, D, D) -> (B, 1, D)
        x = torch.bmm(x, W_r)
        # Shape: (B, D)
        x = x.view(-1, head_embeds.size(1))

        # --- Regularization Block 2 ---
        x = self.bn1(x)
        x = self.hidden_dropout2(x)

        # --- Second Multi-Linear Product & Scoring ---
        # Final projection against all entity embeddings (E^T) to get scores for all tails.
        # Shape: (B, D) mm (D, N_entities) -> (B, N_entities)
        scores = torch.mm(x, self.entity_embedding.weight.transpose(1, 0))
        return scores