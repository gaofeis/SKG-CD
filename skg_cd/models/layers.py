import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LayerNorm(nn.Module):
    """
    Implements a custom Layer Normalization module.

    This layer normalizes the activations of the previous layer for each given
    example in a batch independently. While PyTorch provides a highly optimized
    built-in `torch.nn.LayerNorm`, this custom implementation can be useful for
    educational purposes or specific modifications.

    Attributes:
        d_model (int): The dimension of the model, i.e., the number of features.
        eps (float): A value added to the denominator for numerical stability.
        alpha (nn.Parameter): The learnable scale parameter.
        bias (nn.Parameter): The learnable shift parameter.
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.alpha = nn.Parameter(torch.ones(self.d_model))
        self.bias = nn.Parameter(torch.zeros(self.d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Layer Normalization.

        Args:
            x (torch.Tensor): The input tensor of shape `(batch, seq_len, d_model)`.

        Returns:
            torch.Tensor: The normalized output tensor of shape `(batch, seq_len, d_model)`.
        """
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        norm = self.alpha * (x - mean) / (std + self.eps) + self.bias
        return norm


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    d_k: int,
    mask: torch.Tensor = None,
    dropout: nn.Module = None
) -> torch.Tensor:
    """
    Computes the Scaled Dot-Product Attention.

    Args:
        query (torch.Tensor): Query tensor of shape `(batch, num_heads, seq_len_q, head_dim)`.
        key (torch.Tensor): Key tensor of shape `(batch, num_heads, seq_len_k, head_dim)`.
        value (torch.Tensor): Value tensor of shape `(batch, num_heads, seq_len_v, head_dim)`.
        d_k (int): Dimension of the key/query vectors for scaling.
        mask (torch.Tensor, optional): Boolean mask to prevent attention to certain positions.
                                       Shape is `(batch, 1, seq_len_q, seq_len_k)`. Defaults to None.
        dropout (nn.Module, optional): Dropout layer for attention scores. Defaults to None.

    Returns:
        torch.Tensor: The output of the attention mechanism, of shape `(batch, num_heads, seq_len_q, head_dim)`.
    """
    # (batch, num_heads, seq_len_q, seq_len_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # The mask is broadcastable to the scores tensor.
        scores = scores.masked_fill(mask == 0, -1e9)

    attention_weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # (batch, num_heads, seq_len_q, head_dim)
    output = torch.matmul(attention_weights, value)
    return output


class MultiHeadAttention(nn.Module):
    """
    Implements the Multi-Head Attention mechanism.

    This module splits the model's feature dimension into multiple heads, allowing the model
    to jointly attend to information from different representation subspaces at different positions.

    Args:
        num_heads (int): The number of attention heads.
        d_model (int): The total dimension of the model (must be divisible by num_heads).
        dropout (float, optional): Dropout probability for the attention scores. Defaults to 0.1.
    """
    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass for Multi-Head Attention.

        Args:
            query (torch.Tensor): Query tensor of shape `(batch, seq_len_q, d_model)`.
            key (torch.Tensor): Key tensor of shape `(batch, seq_len_k, d_model)`.
            value (torch.Tensor): Value tensor of shape `(batch, seq_len_v, d_model)`.
            mask (torch.Tensor, optional): Optional mask. Defaults to None.

        Returns:
            torch.Tensor: The output tensor of shape `(batch, seq_len_q, d_model)`.
        """
        batch_size = query.size(0)

        # 1. Apply linear projections and split into heads.
        # (batch, seq_len, d_model) -> (batch, seq_len, num_heads, head_dim)
        query = self.q_linear(query).view(batch_size, -1, self.num_heads, self.head_dim)
        key = self.k_linear(key).view(batch_size, -1, self.num_heads, self.head_dim)
        value = self.v_linear(value).view(batch_size, -1, self.num_heads, self.head_dim)

        # 2. Transpose for attention calculation.
        # (batch, num_heads, seq_len, head_dim)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # 3. Compute scaled dot-product attention.
        attention_output = scaled_dot_product_attention(query, key, value, self.head_dim, mask, self.dropout)

        # 4. Concatenate heads and apply final linear layer.
        # (batch, seq_len, d_model)
        concat = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.out_linear(concat)

        return output


class PositionwiseFeedForward(nn.Module):
    """
    Implements the Position-wise Feed-Forward Network (FFN).

    This consists of two linear transformations with a ReLU activation in between,
    applied identically at each position.

    Args:
        d_model (int): The dimension of the model.
        d_ff (int, optional): The inner dimension of the FFN. Defaults to `d_model * 4`.
        dropout (float, optional): Dropout probability. Defaults to 0.1.
    """
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 4
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the FFN.

        Args:
            x (torch.Tensor): Input tensor of shape `(batch, seq_len, d_model)`.

        Returns:
            torch.Tensor: Output tensor of shape `(batch, seq_len, d_model)`.
        """
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x


class TransformerEncoderLayer(nn.Module):
    """
    Represents a single layer of the Transformer encoder, following the Pre-LN architecture.

    It consists of a multi-head self-attention mechanism followed by a position-wise
    feed-forward network. Layer normalization is applied *before* each sub-layer,
    and residual connections are applied *after*.

    Args:
        d_model (int): The dimension of the model (must be divisible by num_heads).
        num_heads (int): The number of attention heads.
        dropout (float): Dropout probability for sub-layer outputs.
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(num_heads, d_model, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, dropout=dropout)
        self.norm_1 = LayerNorm(d_model)
        self.norm_2 = LayerNorm(d_model)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass for the Transformer Encoder Layer (Pre-LN variant).

        Args:
            x (torch.Tensor): Input tensor of shape `(batch, seq_len, d_model)`.
            mask (torch.Tensor, optional): Mask for the self-attention. Defaults to None.

        Returns:
            torch.Tensor: The output tensor of the same shape as input.
        """
        # --- Self-Attention Sub-layer ---
        # Pre-LN: Normalize before the sub-layer
        normalized_x = self.norm_1(x)
        attention_output = self.self_attn(normalized_x, normalized_x, normalized_x, mask)
        # Residual connection with dropout on the sub-layer output
        x = x + self.dropout_1(attention_output)

        # --- Feed-Forward Sub-layer ---
        # Pre-LN: Normalize before the sub-layer
        normalized_x = self.norm_2(x)
        ff_output = self.feed_forward(normalized_x)
        # Residual connection with dropout on the sub-layer output
        x = x + self.dropout_2(ff_output)

        return x