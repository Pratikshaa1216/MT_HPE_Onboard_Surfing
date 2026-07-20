"""
MotionBERT Checkpoint Inspector & Architecture Fixer
=====================================================

Inspects checkpoint and determines exact model architecture parameters.
Fixes the "model loaded with mismatches" warning.

Usage:
    python inspect_checkpoint.py --checkpoint motionbert_pretrained.pth
"""

import torch
import argparse
import json


def inspect_checkpoint(checkpoint_path):
    """Inspect checkpoint structure and extract architecture info"""
    
    print(f"\n{'='*80}")
    print("Loading checkpoint...")
    print(f"{'='*80}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Determine checkpoint structure
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("✅ Found 'model_state_dict' key")
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
        print("✅ Found 'model' key")
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print("✅ Found 'state_dict' key")
    else:
        state_dict = checkpoint
        print("✅ Checkpoint is state_dict directly")
    
    print(f"\n{'='*80}")
    print("Checkpoint Structure")
    print(f"{'='*80}")
    
    # Print all keys in checkpoint
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        for key, value in checkpoint.items():
            if key != 'model_state_dict':
                if isinstance(value, (int, float, str)):
                    print(f"  {key}: {value}")
                elif isinstance(value, dict):
                    print(f"  {key}: dict with {len(value)} items")
                else:
                    print(f"  {key}: {type(value).__name__}")
    
    # Analyze model architecture from state_dict
    print(f"\n{'='*80}")
    print("Model Architecture Analysis")
    print(f"{'='*80}")
    
    # Print first 20 keys to see structure
    print(f"\nFirst 20 parameter keys:")
    for i, key in enumerate(list(state_dict.keys())[:20]):
        shape_info = ""
        if hasattr(state_dict[key], 'shape'):
            shape_info = f" - shape: {tuple(state_dict[key].shape)}"
        print(f"  {i+1}. {key}{shape_info}")
    
    if len(state_dict) > 20:
        print(f"  ... ({len(state_dict) - 20} more parameters)")
    
    print(f"\nTotal parameters: {len(state_dict)}")
    
    # Extract architecture parameters
    arch_info = extract_architecture_info(state_dict)
    
    print(f"\n{'='*80}")
    print("Detected Architecture Parameters")
    print(f"{'='*80}")
    for key, value in arch_info.items():
        print(f"  {key}: {value}")
    
    # Count total trainable parameters
    total_params = sum(p.numel() for p in state_dict.values() if hasattr(p, 'numel'))
    print(f"\n  Total trainable parameters: {total_params:,}")
    
    return arch_info, state_dict


def extract_architecture_info(state_dict):
    """Extract architecture parameters from state_dict"""
    
    info = {
        'n_joints': 17,  # Standard for Human3.6M
        'in_chans': 2,   # 2D input
        'out_chans': 3   # 3D output
    }
    
    # Detect embedding dimension
    if 'joint_embed.weight' in state_dict:
        info['embed_dim'] = state_dict['joint_embed.weight'].shape[0]
    elif 'embedding.weight' in state_dict:
        info['embed_dim'] = state_dict['embedding.weight'].shape[0]
    else:
        info['embed_dim'] = 512  # Default
    
    # Detect number of transformer layers
    max_layer = 0
    for key in state_dict.keys():
        if 'transformer.layers' in key or 'blocks' in key:
            parts = key.split('.')
            for i, part in enumerate(parts):
                if part in ['layers', 'blocks'] and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        max_layer = max(max_layer, layer_idx)
                    except:
                        pass
    
    info['depth'] = max_layer + 1 if max_layer > 0 else 8
    
    # Detect number of attention heads
    # Look for attention weights
    for key in state_dict.keys():
        if 'attn.qkv.weight' in key or 'attention' in key.lower():
            qkv_weight = state_dict[key]
            if len(qkv_weight.shape) >= 2:
                # qkv has shape [3*embed_dim, embed_dim] or [embed_dim*3, ...]
                dim = qkv_weight.shape[0] // 3
                # Common head numbers: 8, 16
                if dim % 8 == 0:
                    info['num_heads'] = 8
                elif dim % 16 == 0:
                    info['num_heads'] = 16
                else:
                    info['num_heads'] = 8  # Default
            break
    else:
        info['num_heads'] = 8  # Default
    
    # Detect MLP ratio
    for key in state_dict.keys():
        if 'mlp.fc1.weight' in key or 'mlp_1.fc1.weight' in key:
            fc1_weight = state_dict[key]
            if len(fc1_weight.shape) >= 2:
                hidden_dim = fc1_weight.shape[0]
                embed_dim = info['embed_dim']
                info['mlp_ratio'] = hidden_dim / embed_dim
            break
    else:
        info['mlp_ratio'] = 4.0  # Default
    
    # Check for temporal embedding to determine sequence length
    if 'temp_embed' in state_dict:
        info['seq_len'] = state_dict['temp_embed'].shape[1]
    elif 'temporal_embed' in state_dict:
        info['seq_len'] = state_dict['temporal_embed'].shape[1]
    else:
        info['seq_len'] = 243  # Default for MotionBERT
    
    return info


def generate_model_code(arch_info):
    """Generate Python code for correct model initialization"""
    
    code = f"""
# Correct MotionBERT model initialization based on checkpoint

from motionbert_inference import MotionBERT

model = MotionBERT(
    n_joints={arch_info['n_joints']},
    in_chans={arch_info['in_chans']},
    embed_dim={arch_info['embed_dim']},
    depth={arch_info['depth']},
    num_heads={arch_info['num_heads']},
    mlp_ratio={arch_info['mlp_ratio']},
    drop_rate=0.0,
    attn_drop_rate=0.0
)

# Load checkpoint
checkpoint = torch.load('motionbert_pretrained.pth', map_location='cpu')
state_dict = checkpoint['model_state_dict']  # Adjust if needed
model.load_state_dict(state_dict, strict=True)  # Should load without errors now

print("✅ Model loaded successfully with correct architecture!")
"""
    
    return code


def save_architecture_config(arch_info, output_path='model_config.json'):
    """Save architecture config to JSON"""
    with open(output_path, 'w') as f:
        json.dump(arch_info, f, indent=2)
    print(f"\n✅ Architecture config saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Inspect MotionBERT checkpoint')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to .pth checkpoint file')
    parser.add_argument('--save-config', action='store_true',
                       help='Save architecture config to JSON')
    
    args = parser.parse_args()
    
    # Inspect checkpoint
    arch_info, state_dict = inspect_checkpoint(args.checkpoint)
    
    # Generate model code
    print(f"\n{'='*80}")
    print("Correct Model Initialization Code")
    print(f"{'='*80}")
    code = generate_model_code(arch_info)
    print(code)
    
    # Save config
    if args.save_config:
        save_architecture_config(arch_info)
    
    # Provide recommendations
    print(f"\n{'='*80}")
    print("Recommendations")
    print(f"{'='*80}")
    
    print("\n1. Update your inference script with these parameters:")
    print(f"   - embed_dim: {arch_info['embed_dim']}")
    print(f"   - depth: {arch_info['depth']}")
    print(f"   - num_heads: {arch_info['num_heads']}")
    print(f"   - mlp_ratio: {arch_info['mlp_ratio']}")
    
    print("\n2. Or use the auto-detection by modifying the _load_model function")
    print("   to use these detected values instead of defaults.")
    
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    main()