# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""
LoRA (Low-Rank Adaptation) implementation for fine-tuning Phantom models.
This allows parameter-efficient fine-tuning for cooking instructional videos.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class LoRALinear(nn.Module):
    """
    LoRA adapter wrapper for linear layers.
    
    Original: y = Wx + b
    LoRA: y = Wx + b + (x @ A.T @ B.T) * (alpha / rank)
    
    Args:
        linear_layer: Original nn.Linear layer to wrap
        rank: LoRA rank (lower = fewer parameters, default 8)
        alpha: LoRA scaling factor (default 16)
        dropout: Dropout probability for LoRA (default 0.0)
    """
    
    def __init__(
        self, 
        linear_layer: nn.Linear, 
        rank: int = 8, 
        alpha: float = 16.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.linear = linear_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA weights - initialized properly on the same device as the linear layer
        device = next(linear_layer.parameters()).device
        self.lora_A = nn.Parameter(
            torch.randn(rank, linear_layer.in_features, device=device) * 0.02
        )
        self.lora_B = nn.Parameter(torch.zeros(linear_layer.out_features, rank, device=device))
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        
        # Freeze original weights
        for param in self.linear.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with LoRA adaptation."""
        # Original output
        output = self.linear(x)
        
        # LoRA adaptation
        x_dropout = self.dropout(x)
        lora_output = (x_dropout @ self.lora_A.T @ self.lora_B.T) * self.scaling
        
        return output + lora_output
    
    def merge_weights(self) -> nn.Linear:
        """
        Merge LoRA weights into base layer for inference.
        Returns a new Linear layer with merged weights.
        """
        merged_weight = self.linear.weight + (
            self.lora_B @ self.lora_A
        ) * self.scaling
        
        merged_bias = self.linear.bias.clone() if self.linear.bias is not None else None
        
        merged_linear = nn.Linear(
            self.linear.in_features,
            self.linear.out_features,
            bias=merged_bias is not None
        )
        merged_linear.weight.data = merged_weight
        if merged_bias is not None:
            merged_linear.bias.data = merged_bias
        
        return merged_linear


def apply_lora_to_attention(
    attention_module: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Optional[List[str]] = None
) -> None:
    """
    Apply LoRA to an attention module (self-attention or cross-attention).
    
    Args:
        attention_module: WanSelfAttention or WanT2VCrossAttention instance
        rank: LoRA rank
        alpha: LoRA alpha
        target_modules: Which modules to apply LoRA to (default: ['q', 'k', 'v', 'o'])
    """
    if target_modules is None:
        target_modules = ['q', 'k', 'v', 'o']
    
    for name in target_modules:
        if hasattr(attention_module, name):
            linear_layer = getattr(attention_module, name)
            if isinstance(linear_layer, nn.Linear):
                setattr(
                    attention_module, 
                    name, 
                    LoRALinear(linear_layer, rank=rank, alpha=alpha)
                )


def apply_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    target_blocks: Optional[List[int]] = None,
    target_attention_types: Optional[List[str]] = None
) -> nn.Module:
    """
    Apply LoRA to a WanModel for fine-tuning.
    
    Args:
        model: WanModel instance
        rank: LoRA rank (default 8, increase for better quality but more params)
        alpha: LoRA alpha scaling factor (default 16)
        target_blocks: Which transformer blocks to apply LoRA to (None = all)
        target_attention_types: Which attention types ['self', 'cross'] (None = both)
    
    Returns:
        Model with LoRA applied (base weights frozen)
    """
    if target_attention_types is None:
        target_attention_types = ['self', 'cross']
    
    # Freeze all base parameters first
    for param in model.parameters():
        param.requires_grad = False
    
    # Apply LoRA to attention blocks
    blocks_to_process = target_blocks if target_blocks else range(len(model.blocks))
    
    for block_idx in blocks_to_process:
        block = model.blocks[block_idx]
        
        # Self-attention
        if 'self' in target_attention_types:
            apply_lora_to_attention(
                block.self_attn,
                rank=rank,
                alpha=alpha
            )
        
        # Cross-attention
        if 'cross' in target_attention_types:
            apply_lora_to_attention(
                block.cross_attn,
                rank=rank,
                alpha=alpha
            )
    
    # Optionally apply to text embedding (for better text understanding)
    # Uncomment if you want to fine-tune text embeddings too
    # if hasattr(model, 'text_embedding'):
    #     for i, layer in enumerate(model.text_embedding):
    #         if isinstance(layer, nn.Linear):
    #             model.text_embedding[i] = LoRALinear(layer, rank=rank, alpha=alpha)
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"LoRA applied: {trainable_params:,} trainable params "
          f"({100 * trainable_params / total_params:.2f}% of total)")
    
    return model


def save_lora_weights(model: nn.Module, path: str) -> None:
    """
    Save only LoRA weights to a file.
    
    Args:
        model: Model with LoRA applied
        path: Path to save LoRA weights
    """
    lora_state_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            lora_state_dict[f"{name}.lora_A"] = module.lora_A
            lora_state_dict[f"{name}.lora_B"] = module.lora_B
    
    torch.save(lora_state_dict, path)
    print(f"Saved LoRA weights to {path}")


def load_lora_weights(model: nn.Module, path: str) -> None:
    """
    Load LoRA weights into a model.
    
    Args:
        model: Model to load LoRA weights into
        path: Path to LoRA weights file
    """
    lora_state_dict = torch.load(path, map_location='cpu')
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            if f"{name}.lora_A" in lora_state_dict:
                module.lora_A.data = lora_state_dict[f"{name}.lora_A"]
            if f"{name}.lora_B" in lora_state_dict:
                module.lora_B.data = lora_state_dict[f"{name}.lora_B"]
    
    print(f"Loaded LoRA weights from {path}")

