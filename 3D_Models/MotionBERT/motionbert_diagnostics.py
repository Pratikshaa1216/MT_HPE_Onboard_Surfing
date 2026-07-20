"""
MotionBERT Complete Diagnostic System
======================================
Analyzes everything to find the root cause of poor 3D pose estimation.

This script will:
1. Analyze training data statistics
2. Test model output patterns
3. Compare training vs inference preprocessing
4. Identify scale/normalization issues
5. Provide specific fix recommendations
"""

import torch
import torch.nn as nn
import numpy as np
import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
import cv2


# ============================================================================
# Model Architecture
# ============================================================================

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0])
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DSTformer(nn.Module):
    def __init__(self, dim_in=2, dim_out=3, dim_feat=512, dim_rep=512, 
                 depth=5, num_heads=8, mlp_ratio=4., num_joints=17, 
                 maxlen=243, drop_path_rate=0.1):
        super().__init__()
        
        self.num_joints = num_joints
        self.maxlen = maxlen
        
        self.joint_embed = nn.Linear(dim_in, dim_feat)
        self.pos_embed = nn.Parameter(torch.zeros(1, maxlen, num_joints, dim_feat))
        
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=dim_feat,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path_rate * i / (depth - 1) if depth > 1 else 0.
            ) for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim_feat)
        self.head = nn.Linear(dim_feat, dim_out)
        
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        B, T, J, C = x.shape
        x = self.joint_embed(x)
        x = x + self.pos_embed[:, :T, :, :]
        x = x.reshape(B, T * J, -1)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        x = self.head(x)
        x = x.reshape(B, T, J, 3)
        
        return x


# ============================================================================
# DIAGNOSTIC 1: Training Data Analysis
# ============================================================================

def diagnose_training_data(data_dir='clean_data_normalized'):
    """Analyze training data statistics"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC 1: TRAINING DATA ANALYSIS")
    print("="*80)
    
    results = {}
    
    try:
        train_2d = np.load(f'{data_dir}/train_2d.npz', allow_pickle=True)
        train_3d = np.load(f'{data_dir}/train_3d.npz', allow_pickle=True)
        
        poses_2d = train_2d['positions_2d']
        poses_3d = train_3d['positions_3d']
        
        print(f"\n Data Shapes:")
        print(f"  2D poses: {poses_2d.shape}")
        print(f"  3D poses: {poses_3d.shape}")
        
        # 2D statistics
        print(f"\n 2D Pose Statistics (Training Data):")
        print(f"  X range: [{poses_2d[..., 0].min():.4f}, {poses_2d[..., 0].max():.4f}]")
        print(f"  Y range: [{poses_2d[..., 1].min():.4f}, {poses_2d[..., 1].max():.4f}]")
        print(f"  Mean: [{poses_2d[..., 0].mean():.4f}, {poses_2d[..., 1].mean():.4f}]")
        print(f"  Std: [{poses_2d[..., 0].std():.4f}, {poses_2d[..., 1].std():.4f}]")
        
        results['train_2d_range'] = {
            'x': [float(poses_2d[..., 0].min()), float(poses_2d[..., 0].max())],
            'y': [float(poses_2d[..., 1].min()), float(poses_2d[..., 1].max())]
        }
        
        # 3D statistics
        print(f"\n 3D Pose Statistics (Training Data):")
        print(f"  X range: [{poses_3d[..., 0].min():.4f}, {poses_3d[..., 0].max():.4f}]")
        print(f"  Y range: [{poses_3d[..., 1].min():.4f}, {poses_3d[..., 1].max():.4f}]")
        print(f"  Z range: [{poses_3d[..., 2].min():.4f}, {poses_3d[..., 2].max():.4f}]")
        print(f"  Mean: [{poses_3d[..., 0].mean():.4f}, {poses_3d[..., 1].mean():.4f}, {poses_3d[..., 2].mean():.4f}]")
        print(f"  Std: [{poses_3d[..., 0].std():.4f}, {poses_3d[..., 1].std():.4f}, {poses_3d[..., 2].std():.4f}]")
        
        results['train_3d_range'] = {
            'x': [float(poses_3d[..., 0].min()), float(poses_3d[..., 0].max())],
            'y': [float(poses_3d[..., 1].min()), float(poses_3d[..., 1].max())],
            'z': [float(poses_3d[..., 2].min()), float(poses_3d[..., 2].max())]
        }
        
        # Bone length analysis
        print(f"\n Bone Lengths (Training 3D Data):")
        torso_lengths = np.linalg.norm(poses_3d[:, 8] - poses_3d[:, 0], axis=-1)
        left_arm_lengths = np.linalg.norm(poses_3d[:, 13] - poses_3d[:, 11], axis=-1)
        right_arm_lengths = np.linalg.norm(poses_3d[:, 16] - poses_3d[:, 14], axis=-1)
        
        print(f"  Torso (hip-neck): mean={torso_lengths.mean():.4f}, std={torso_lengths.std():.4f}")
        print(f"  Left arm: mean={left_arm_lengths.mean():.4f}, std={left_arm_lengths.std():.4f}")
        print(f"  Right arm: mean={right_arm_lengths.mean():.4f}, std={right_arm_lengths.std():.4f}")
        
        results['train_bone_lengths'] = {
            'torso_mean': float(torso_lengths.mean()),
            'torso_std': float(torso_lengths.std()),
            'left_arm_mean': float(left_arm_lengths.mean()),
            'right_arm_mean': float(right_arm_lengths.mean())
        }
        
        # Check if data is centered
        print(f"\n Centering Check:")
        root_2d = poses_2d[:, 0]  # Hip joint
        root_3d = poses_3d[:, 0]
        print(f"  2D root mean: [{root_2d[:, 0].mean():.4f}, {root_2d[:, 1].mean():.4f}]")
        print(f"  3D root mean: [{root_3d[:, 0].mean():.4f}, {root_3d[:, 1].mean():.4f}, {root_3d[:, 2].mean():.4f}]")
        
        # CRITICAL: Check if 2D data is normalized to [-1, 1] or pixel coordinates
        if poses_2d.max() > 2.0:
            print(f"\n  WARNING: 2D data appears to be in PIXEL coordinates, not normalized!")
            results['2d_format'] = 'pixels'
        elif poses_2d.min() >= -1.1 and poses_2d.max() <= 1.1:
            print(f"\n 2D data is normalized to [-1, 1]")
            results['2d_format'] = 'normalized'
        else:
            print(f"\n  WARNING: 2D data has unexpected range!")
            results['2d_format'] = 'unknown'
        
        return results
        
    except Exception as e:
        print(f"\n Error loading training data: {e}")
        return None


# ============================================================================
# DIAGNOSTIC 2: Model Output Analysis
# ============================================================================

def diagnose_model_output(model, device, data_dir='clean_data_normalized', num_samples=100):
    """Test model with training data samples"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC 2: MODEL OUTPUT ANALYSIS")
    print("="*80)
    
    try:
        train_2d = np.load(f'{data_dir}/train_2d.npz', allow_pickle=True)
        train_3d = np.load(f'{data_dir}/train_3d.npz', allow_pickle=True)
        
        poses_2d = train_2d['positions_2d']
        poses_3d_gt = train_3d['positions_3d']
        
        # Sample sequences
        seq_len = 243
        stride = 81
        sequences = []
        gt_3d = []
        
        for i in range(0, min(len(poses_2d) - seq_len, num_samples * stride), stride):
            sequences.append(poses_2d[i:i+seq_len])
            gt_3d.append(poses_3d_gt[i+seq_len//2])  # Middle frame
        
        sequences = np.array(sequences[:num_samples])
        gt_3d = np.array(gt_3d[:num_samples])
        
        print(f"\n Testing model with {len(sequences)} training sequences...")
        
        # Run model
        model.eval()
        all_outputs = []
        
        with torch.no_grad():
            for seq in sequences:
                input_tensor = torch.from_numpy(seq).float().unsqueeze(0).to(device)
                output = model(input_tensor)
                mid_idx = seq_len // 2
                all_outputs.append(output[0, mid_idx].cpu().numpy())
        
        all_outputs = np.array(all_outputs)
        
        # Analyze outputs
        print(f"\n Model Output Statistics:")
        print(f"  X range: [{all_outputs[..., 0].min():.6f}, {all_outputs[..., 0].max():.6f}]")
        print(f"  Y range: [{all_outputs[..., 1].min():.6f}, {all_outputs[..., 1].max():.6f}]")
        print(f"  Z range: [{all_outputs[..., 2].min():.6f}, {all_outputs[..., 2].max():.6f}]")
        print(f"  Mean magnitude: {np.abs(all_outputs).mean():.6f}")
        print(f"  Max magnitude: {np.abs(all_outputs).max():.6f}")
        
        # Bone lengths from predictions
        print(f"\n Predicted Bone Lengths:")
        torso_pred = np.linalg.norm(all_outputs[:, 8] - all_outputs[:, 0], axis=-1)
        left_arm_pred = np.linalg.norm(all_outputs[:, 13] - all_outputs[:, 11], axis=-1)
        
        print(f"  Torso: mean={torso_pred.mean():.6f}, std={torso_pred.std():.6f}")
        print(f"  Left arm: mean={left_arm_pred.mean():.6f}, std={left_arm_pred.std():.6f}")
        
        # Compare with ground truth
        print(f"\n Ground Truth Statistics (same samples):")
        print(f"  X range: [{gt_3d[..., 0].min():.6f}, {gt_3d[..., 0].max():.6f}]")
        print(f"  Y range: [{gt_3d[..., 1].min():.6f}, {gt_3d[..., 1].max():.6f}]")
        print(f"  Z range: [{gt_3d[..., 2].min():.6f}, {gt_3d[..., 2].max():.6f}]")
        
        torso_gt = np.linalg.norm(gt_3d[:, 8] - gt_3d[:, 0], axis=-1)
        print(f"\n Ground Truth Bone Lengths:")
        print(f"  Torso: mean={torso_gt.mean():.6f}, std={torso_gt.std():.6f}")
        
        # CRITICAL: Calculate scale mismatch
        print(f"\n  SCALE MISMATCH ANALYSIS:")
        scale_ratio = torso_gt.mean() / (torso_pred.mean() + 1e-10)
        print(f"  Torso scale ratio (GT/Pred): {scale_ratio:.4f}")
        
        if scale_ratio > 10:
            print(f"    CRITICAL: Model output is {scale_ratio:.1f}x TOO SMALL!")
        elif scale_ratio > 2:
            print(f"    WARNING: Model output is {scale_ratio:.1f}x smaller than expected")
        elif scale_ratio < 0.5:
            print(f"    WARNING: Model output is {1/scale_ratio:.1f}x larger than expected")
        else:
            print(f"   Scale appears reasonable")
        
        # Correlation analysis
        print(f"\n Prediction Accuracy:")
        for axis, name in enumerate(['X', 'Y', 'Z']):
            corr = np.corrcoef(all_outputs[..., axis].flatten(), gt_3d[..., axis].flatten())[0, 1]
            print(f"  {name}-axis correlation: {corr:.4f}")
        
        return {
            'output_range': {
                'x': [float(all_outputs[..., 0].min()), float(all_outputs[..., 0].max())],
                'y': [float(all_outputs[..., 1].min()), float(all_outputs[..., 1].max())],
                'z': [float(all_outputs[..., 2].min()), float(all_outputs[..., 2].max())]
            },
            'scale_ratio': float(scale_ratio),
            'torso_pred_mean': float(torso_pred.mean()),
            'torso_gt_mean': float(torso_gt.mean())
        }
        
    except Exception as e:
        print(f"\n Error in model output analysis: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# DIAGNOSTIC 3: Preprocessing Verification
# ============================================================================

def diagnose_preprocessing(data_dir='clean_data_normalized'):
    """Verify preprocessing consistency"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC 3: PREPROCESSING VERIFICATION")
    print("="*80)
    
    try:
        train_2d = np.load(f'{data_dir}/train_2d.npz', allow_pickle=True)
        poses_2d = train_2d['positions_2d']
        
        # Sample one pose
        sample_pose = poses_2d[0].copy()
        
        print(f"\n Original 2D pose (first frame):")
        print(f"  Range: [{sample_pose.min():.4f}, {sample_pose.max():.4f}]")
        print(f"  Shape: {sample_pose.shape}")
        
        # Check if it's already preprocessed or needs preprocessing
        if sample_pose.max() > 2.0:
            print(f"\n  Data appears to be in PIXEL coordinates")
            print(f"  Training code should preprocess this!")
            
            # Simulate what training does
            print(f"\n What training preprocessing SHOULD do:")
            print(f"  1. Normalize to [0, 1] by dividing by image dimensions")
            print(f"  2. Scale to [-1, 1] by doing: x*2 - 1")
            print(f"  3. Center on root joint")
            
        else:
            print(f"\n Data appears pre-normalized to [-1, 1]")
            
            # Check centering
            root = sample_pose[0:1].copy()
            centered = sample_pose - root
            
            print(f"\n Centering check:")
            print(f"  Root position: [{root[0, 0]:.4f}, {root[0, 1]:.4f}]")
            print(f"  After centering range: [{centered.min():.4f}, {centered.max():.4f}]")
        
    except Exception as e:
        print(f"\n Error: {e}")


# ============================================================================
# DIAGNOSTIC 4: Layer-wise Analysis
# ============================================================================

def diagnose_model_layers(model, device, data_dir='clean_data_normalized'):
    """Analyze what each layer is doing"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC 4: LAYER-WISE ANALYSIS")
    print("="*80)
    
    try:
        train_2d = np.load(f'{data_dir}/train_2d.npz', allow_pickle=True)
        poses_2d = train_2d['positions_2d']
        
        # Get one sequence
        seq_len = 243
        sample_seq = poses_2d[:seq_len]
        
        input_tensor = torch.from_numpy(sample_seq).float().unsqueeze(0).to(device)
        
        print(f"\n Analyzing layer activations...")
        
        model.eval()
        with torch.no_grad():
            # Input embedding
            B, T, J, C = input_tensor.shape
            x = model.joint_embed(input_tensor)
            print(f"  After joint_embed: {x.abs().mean():.6f} (mean abs)")
            
            x = x + model.pos_embed[:, :T, :, :]
            print(f"  After pos_embed: {x.abs().mean():.6f} (mean abs)")
            
            x = x.reshape(B, T * J, -1)
            
            # Through transformer blocks
            for i, block in enumerate(model.blocks):
                x = block(x)
                print(f"  After block {i}: {x.abs().mean():.6f} (mean abs)")
            
            # Final layers
            x = model.norm(x)
            print(f"  After norm: {x.abs().mean():.6f} (mean abs)")
            
            x = model.head(x)
            print(f"  After head (FINAL OUTPUT): {x.abs().mean():.6f} (mean abs)")
            
            x = x.reshape(B, T, J, 3)
            mid_pose = x[0, T//2].cpu().numpy()
            
            print(f"\n Final output statistics:")
            print(f"  Mean: {mid_pose.mean():.6f}")
            print(f"  Std: {mid_pose.std():.6f}")
            print(f"  Max abs: {np.abs(mid_pose).max():.6f}")
        
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# DIAGNOSTIC 5: Visual Comparison
# ============================================================================

def create_diagnostic_plots(data_dir='clean_data_normalized', output_dir='diagnostics'):
    """Create visualizations for diagnosis"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC 5: CREATING DIAGNOSTIC PLOTS")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        train_2d = np.load(f'{data_dir}/train_2d.npz', allow_pickle=True)
        train_3d = np.load(f'{data_dir}/train_3d.npz', allow_pickle=True)
        
        poses_2d = train_2d['positions_2d']
        poses_3d = train_3d['positions_3d']
        
        # Plot 1: Data distributions
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 2D distributions
        axes[0, 0].hist(poses_2d[..., 0].flatten(), bins=50, alpha=0.7)
        axes[0, 0].set_title('2D X Distribution')
        axes[0, 0].set_xlabel('Value')
        
        axes[0, 1].hist(poses_2d[..., 1].flatten(), bins=50, alpha=0.7)
        axes[0, 1].set_title('2D Y Distribution')
        axes[0, 1].set_xlabel('Value')
        
        # 3D distributions
        axes[1, 0].hist(poses_3d[..., 0].flatten(), bins=50, alpha=0.7, color='red')
        axes[1, 0].set_title('3D X Distribution')
        axes[1, 0].set_xlabel('Value')
        
        axes[1, 1].hist(poses_3d[..., 1].flatten(), bins=50, alpha=0.7, color='green')
        axes[1, 1].set_title('3D Y Distribution')
        axes[1, 1].set_xlabel('Value')
        
        axes[1, 2].hist(poses_3d[..., 2].flatten(), bins=50, alpha=0.7, color='blue')
        axes[1, 2].set_title('3D Z Distribution')
        axes[1, 2].set_xlabel('Value')
        
        # Sample poses
        sample_2d = poses_2d[0]
        axes[0, 2].scatter(sample_2d[:, 0], sample_2d[:, 1])
        axes[0, 2].set_title('Sample 2D Pose')
        axes[0, 2].set_aspect('equal')
        axes[0, 2].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/data_distributions.png', dpi=150)
        print(f" Saved: {output_dir}/data_distributions.png")
        plt.close()
        
        # Plot 2: Bone length distributions
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        torso = np.linalg.norm(poses_3d[:, 8] - poses_3d[:, 0], axis=-1)
        left_arm = np.linalg.norm(poses_3d[:, 13] - poses_3d[:, 11], axis=-1)
        right_arm = np.linalg.norm(poses_3d[:, 16] - poses_3d[:, 14], axis=-1)
        
        axes[0].hist(torso, bins=50, alpha=0.7, color='green')
        axes[0].set_title(f'Torso Length\nMean: {torso.mean():.4f}')
        axes[0].set_xlabel('Length')
        
        axes[1].hist(left_arm, bins=50, alpha=0.7, color='blue')
        axes[1].set_title(f'Left Arm Length\nMean: {left_arm.mean():.4f}')
        axes[1].set_xlabel('Length')
        
        axes[2].hist(right_arm, bins=50, alpha=0.7, color='red')
        axes[2].set_title(f'Right Arm Length\nMean: {right_arm.mean():.4f}')
        axes[2].set_xlabel('Length')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/bone_lengths.png', dpi=150)
        print(f" Saved: {output_dir}/bone_lengths.png")
        plt.close()
        
    except Exception as e:
        print(f" Error creating plots: {e}")


# ============================================================================
# Main Diagnostic Runner
# ============================================================================

def run_full_diagnosis(model_path, data_dir='clean_data_normalized', device='cuda'):
    """Run complete diagnostic suite"""
    
    print("\n" + "="*80)
    print("="*80)
    print("  MOTIONBERT COMPLETE DIAGNOSTIC SYSTEM")
    print("="*80)
    print("="*80)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"\n Using device: {device}")
    
    # Create output directory
    output_dir = 'diagnostics'
    os.makedirs(output_dir, exist_ok=True)
    
    diagnostic_results = {}
    
    # 1. Training data analysis
    print("\n" + " STEP 1/5: Analyzing training data...")
    data_results = diagnose_training_data(data_dir)
    if data_results:
        diagnostic_results['training_data'] = data_results
    
    # 2. Model output analysis
    print("\n" + " STEP 2/5: Analyzing model outputs...")
    try:
        model = DSTformer(
            dim_in=2, dim_out=3, dim_feat=512, dim_rep=512,
            depth=5, num_heads=8, mlp_ratio=4.,
            num_joints=17, maxlen=243, drop_path_rate=0.1
        )
        
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        
        model_results = diagnose_model_output(model, device, data_dir)
        if model_results:
            diagnostic_results['model_output'] = model_results
        
        # 3. Preprocessing verification
        print("\n" + " STEP 3/5: Verifying preprocessing...")
        diagnose_preprocessing(data_dir)
        
        # 4. Layer analysis
        print("\n" + " STEP 4/5: Analyzing model layers...")
        diagnose_model_layers(model, device, data_dir)
        
    except Exception as e:
        print(f"\n Error loading model: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. Create plots
    print("\n" + " STEP 5/5: Creating diagnostic plots...")
    create_diagnostic_plots(data_dir, output_dir)
    
    # Save results
    results_path = f'{output_dir}/diagnostic_results.json'
    with open(results_path, 'w') as f:
        json.dump(diagnostic_results, f, indent=2)
    print(f"\n Saved results: {results_path}")
    
    # Generate recommendations
    print("\n" + "="*80)
    print("="*80)
    print("  RECOMMENDATIONS")
    print("="*80)
    print("="*80)
    
    if 'model_output' in diagnostic_results:
        scale_ratio = diagnostic_results['model_output']['scale_ratio']
        
        print(f"\n Based on analysis:")
        print(f"  Scale mismatch ratio: {scale_ratio:.4f}")
        
        if scale_ratio > 10:
            print(f"\n CRITICAL ISSUE: Model output is {scale_ratio:.1f}x too small!")
            print(f"\n LIKELY CAUSES:")
            print(f"  1. Training 3D data was NOT properly normalized")
            print(f"  2. Training used different preprocessing than documented")
            print(f"  3. Model's output head needs different initialization")
            
            print(f"\n🔧 RECOMMENDED FIXES:")
            print(f"  FIX 1: Add output scaling layer during inference:")
            print(f"         output = model(input) * {scale_ratio:.2f}")
            print(f"  ")
            print(f"  FIX 2: Re-check your training data normalization")
            print(f"         Your 3D data should be in meters (0.4-0.6m torso)")
            print(f"  ")
            print(f"  FIX 3: Fine-tune only the output head with correct scaling")
            
        elif scale_ratio > 2:
            print(f"\n  Model output is {scale_ratio:.1f}x smaller than expected")
            print(f"\n🔧 RECOMMENDED FIX:")
            print(f"  Apply correction factor: output = model(input) * {scale_ratio:.2f}")
        
        else:
            print(f"\n Scale appears reasonable")
            print(f"\n🔧 CHECK:")
            print(f"  1. Temporal smoothing parameters")
            print(f"  2. 2D detection quality")
            print(f"  3. Camera perspective effects")
    
    print(f"\n{'='*80}")
    print(f"Diagnostic complete! Check '{output_dir}/' for detailed results.")
    print(f"{'='*80}\n")
    
    return diagnostic_results


# ============================================================================
# Command Line Interface
# ============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='MotionBERT Complete Diagnostic System')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to fine-tuned model')
    parser.add_argument('--data_dir', type=str, default='clean_data_normalized',
                       help='Training data directory')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'])
    
    args = parser.parse_args()
    
    results = run_full_diagnosis(
        model_path=args.model_path,
        data_dir=args.data_dir,
        device=args.device
    )