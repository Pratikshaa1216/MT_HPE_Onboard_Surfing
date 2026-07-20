"""
MotionBERT Training - FINAL CORRECTED VERSION
==============================================

CRITICAL FIXES:
1. Proper batch size (16 instead of 2) with gradient accumulation
2. Data augmentation to prevent mode collapse
3. Diversity-aware loss function
4. Better learning rate schedule
5. Early stopping with patience
6. Monitoring of output diversity

This uses your PROVEN data that works with GraphMLP!
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
from tqdm import tqdm
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import proven evaluation code
sys.path.insert(0, 'common')
import eval_cal
from utils import AccumLoss, define_error_list, print_error


# ============================================================================
# Model Architecture (Same as before)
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
# CRITICAL: Enhanced Dataset with Augmentation
# ============================================================================

class MotionBERTDataset(Dataset):
    """Dataset with proper augmentation to prevent mode collapse"""
    
    def __init__(self, data_2d_path, data_3d_path, seq_len=243, stride=81, train=True):
        print(f"\n{'='*80}")
        print(f"Loading {'TRAIN' if train else 'TEST'} data...")
        print(f"{'='*80}")
        
        data_2d = np.load(data_2d_path, allow_pickle=True)
        data_3d = np.load(data_3d_path, allow_pickle=True)
        
        self.poses_2d = data_2d['positions_2d']
        self.poses_3d = data_3d['positions_3d']
        
        print(f"  2D shape: {self.poses_2d.shape}")
        print(f"  3D shape: {self.poses_3d.shape}")
        
        self.seq_len = seq_len
        self.stride = stride
        self.train = train
        
        # Create sequences
        self.sequences = []
        N = len(self.poses_2d)
        
        for i in range(0, N - seq_len + 1, stride):
            self.sequences.append(i)
        
        print(f"  Sequences: {len(self.sequences)}")
        print(f"  Seq length: {seq_len}, Stride: {stride}")
        print(f"{'='*80}\n")
    
    def augment_pose(self, pose_2d, pose_3d):
        """
        Augment 2D and 3D poses consistently.
        This is CRITICAL to prevent mode collapse!
        """
        if not self.train:
            return pose_2d, pose_3d
        
        pose_2d_aug = pose_2d.copy()
        pose_3d_aug = pose_3d.copy()
        
        # 1. Random horizontal flip (50% chance)
        if np.random.rand() > 0.5:
            # Flip X coordinates
            pose_2d_aug[:, :, 0] *= -1
            pose_3d_aug[:, :, 0] *= -1
            
            # Swap left/right joints
            left_joints = [4, 5, 6, 11, 12, 13]
            right_joints = [1, 2, 3, 14, 15, 16]
            
            # Swap in 2D
            temp = pose_2d_aug[:, left_joints, :].copy()
            pose_2d_aug[:, left_joints, :] = pose_2d_aug[:, right_joints, :]
            pose_2d_aug[:, right_joints, :] = temp
            
            # Swap in 3D
            temp = pose_3d_aug[:, left_joints, :].copy()
            pose_3d_aug[:, left_joints, :] = pose_3d_aug[:, right_joints, :]
            pose_3d_aug[:, right_joints, :] = temp
        
        # 2. Random scale (±8%)
        scale = np.random.uniform(0.92, 1.08)
        pose_2d_aug = pose_2d_aug * scale
        pose_3d_aug = pose_3d_aug * scale
        
        # 3. Small random noise (helps diversity)
        noise_2d = np.random.normal(0, 0.01, pose_2d_aug.shape)
        pose_2d_aug = pose_2d_aug + noise_2d
        
        # Clip 2D to valid range
        pose_2d_aug = np.clip(pose_2d_aug, -1.0, 1.0)
        
        return pose_2d_aug, pose_3d_aug
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        start_idx = self.sequences[idx]
        end_idx = start_idx + self.seq_len
        
        input_2d = self.poses_2d[start_idx:end_idx]
        target_3d = self.poses_3d[start_idx:end_idx]
        
        # Apply augmentation
        input_2d, target_3d = self.augment_pose(input_2d, target_3d)
        
        input_2d = torch.from_numpy(input_2d).float()
        target_3d = torch.from_numpy(target_3d).float()
        
        return input_2d, target_3d


# ============================================================================
# CRITICAL: Diversity-Aware Loss
# ============================================================================

class DiversityAwareLoss(nn.Module):
    """
    Loss that penalizes mode collapse by encouraging output diversity.
    This is the KEY to preventing your model from outputting the same pose!
    """
    
    def __init__(self, diversity_weight=0.1):
        super().__init__()
        self.diversity_weight = diversity_weight
        self.mse = nn.MSELoss()
    
    def forward(self, predictions, targets):
        """
        Args:
            predictions: (B, T, J, 3)
            targets: (B, T, J, 3)
        """
        # Main reconstruction loss
        mse_loss = self.mse(predictions, targets)
        
        # Diversity loss: encourage varied outputs
        # Compute standard deviation across batch
        pred_std = predictions.reshape(predictions.size(0), -1).std(dim=0).mean()
        target_std = targets.reshape(targets.size(0), -1).std(dim=0).mean()
        
        # Penalize if predictions have lower std than targets
        diversity_loss = torch.relu(target_std - pred_std)
        
        # Total loss
        total_loss = mse_loss + self.diversity_weight * diversity_loss
        
        return total_loss, mse_loss.item(), diversity_loss.item()


# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device, epoch, 
                grad_accum_steps=1):
    """
    Training epoch with gradient accumulation for effective larger batch size.
    """
    model.train()
    
    total_loss = 0
    total_mse = 0
    total_diversity = 0
    n_samples = 0
    
    optimizer.zero_grad()
    
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}', ncols=120)
    
    for batch_idx, (input_2d, target_3d) in enumerate(progress_bar):
        input_2d = input_2d.to(device)
        target_3d = target_3d.to(device)
        
        # Forward pass
        output_3d = model(input_2d)
        
        # Compute loss
        loss, mse_loss, div_loss = criterion(output_3d, target_3d)
        
        # Scale loss by accumulation steps
        loss = loss / grad_accum_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights every grad_accum_steps
        if (batch_idx + 1) % grad_accum_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        # Track metrics
        batch_size = input_2d.size(0)
        total_loss += loss.item() * batch_size * grad_accum_steps
        total_mse += mse_loss * batch_size
        total_diversity += div_loss * batch_size
        n_samples += batch_size
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{mse_loss*1000:.1f}mm',
            'div': f'{div_loss:.4f}'
        })
    
    # Final optimizer step if needed
    if len(dataloader) % grad_accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
    
    avg_loss = total_loss / n_samples * 1000
    avg_mse = total_mse / n_samples * 1000
    avg_div = total_diversity / n_samples
    
    return avg_loss, avg_mse, avg_div


def evaluate(model, dataloader, device):
    """Evaluation using proven eval_cal.py code"""
    model.eval()
    
    actions = ['custom']
    action_error = define_error_list(actions)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for input_2d, target_3d in tqdm(dataloader, desc='Evaluating', ncols=100):
            input_2d = input_2d.to(device)
            target_3d = target_3d.to(device)
            
            output_3d = model(input_2d)
            
            # Track for diversity metrics
            all_preds.append(output_3d.cpu())
            all_targets.append(target_3d.cpu())
            
            # Compute MPJPE using proven code
            action = ['custom'] * input_2d.size(0)
            action_error = eval_cal.test_calculation(
                output_3d, target_3d, action, action_error, 
                'custom', None
            )
    
    # Get metrics
    p1, p2, pck, auc = print_error('custom', action_error, False)
    
    # Per-joint errors
    per_joint_errors = None
    if 'custom' in action_error and hasattr(action_error['custom'], 'p1_matrix'):
        if action_error['custom'].p1_matrix is not None:
            per_joint_errors = action_error['custom'].p1_matrix[0]
    
    # Diversity metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    pred_std = all_preds.std(dim=0).mean().item()
    target_std = all_targets.std(dim=0).mean().item()
    diversity_ratio = pred_std / target_std if target_std > 0 else 0
    
    print(f"  MPJPE: {p1:.2f}mm, P-MPJPE: {p2:.2f}mm")
    print(f"  PCK: {pck:.2f}%, AUC: {auc:.4f}")
    print(f"  Diversity: pred_std={pred_std*1000:.1f}mm, target_std={target_std*1000:.1f}mm, ratio={diversity_ratio:.2f}")
    
    return p1, p2, pck, auc, per_joint_errors, diversity_ratio


# ============================================================================
# Visualization Functions (from GraphMLP)
# ============================================================================

def plot_comprehensive_results(history, per_joint_errors, checkpoint_dir):
    """Same comprehensive plots as GraphMLP"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(20, 12))
    epochs = history['epoch']
    
    # 1. Loss
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (mm)', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. MPJPE
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(epochs, history['test_p1'], 'r-', label='MPJPE', linewidth=2, marker='o')
    ax2.plot(epochs, history['test_p2'], 'g-', label='P-MPJPE', linewidth=2, marker='s')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Error (mm)', fontsize=12)
    ax2.set_title('MPJPE Metrics', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. PCK/AUC
    ax3 = plt.subplot(2, 3, 3)
    ax3_twin = ax3.twinx()
    l1 = ax3.plot(epochs, history['test_pck'], 'purple', label='PCK', linewidth=2)
    l2 = ax3_twin.plot(epochs, history['test_auc'], 'orange', label='AUC', linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('PCK (%)', fontsize=12, color='purple')
    ax3_twin.set_ylabel('AUC', fontsize=12, color='orange')
    ax3.set_title('PCK and AUC', fontsize=14, fontweight='bold')
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='best')
    ax3.grid(True, alpha=0.3)
    
    # 4. Per-joint errors
    if per_joint_errors is not None:
        ax4 = plt.subplot(2, 3, 4)
        joint_names = ['Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
                       'Spine', 'Thorax', 'Neck', 'Head', 'LShoulder', 'LElbow', 
                       'LWrist', 'RShoulder', 'RElbow', 'RWrist']
        bars = ax4.barh(range(17), per_joint_errors * 1000)
        ax4.set_yticks(range(17))
        ax4.set_yticklabels(joint_names, fontsize=9)
        ax4.set_xlabel('Error (mm)', fontsize=12)
        ax4.set_title('Per-Joint MPJPE', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')
    
    # 5. Diversity ratio
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(epochs, history['diversity_ratio'], 'orange', linewidth=2, marker='D')
    ax5.axhline(y=1.0, color='green', linestyle='--', label='Target (1.0)')
    ax5.axhline(y=0.5, color='red', linestyle='--', label='Warning (0.5)')
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Diversity Ratio', fontsize=12)
    ax5.set_title('Output Diversity (Pred Std / Target Std)', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    
    # 6. Improvement
    ax6 = plt.subplot(2, 3, 6)
    improvement = ((history['test_p1'][0] - np.array(history['test_p1'])) / history['test_p1'][0]) * 100
    ax6.plot(epochs, improvement, 'r-', linewidth=2, marker='o')
    ax6.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax6.set_xlabel('Epoch', fontsize=12)
    ax6.set_ylabel('Improvement (%)', fontsize=12)
    ax6.set_title('Error Reduction', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(checkpoint_dir, 'comprehensive_results.png'), dpi=300)
    plt.close()
    print(f"Saved plots")


# ============================================================================
# Main Training
# ============================================================================

def main():
    print("\n" + "="*80)
    print(" "*15 + "MotionBERT Training - FINAL CORRECTED")
    print("="*80)
    
    # OPTIMIZED Configuration
    config = {
        'data_dir': 'clean_data_normalized',
        'checkpoint_dir': 'checkpoints/motionbert_corrected',
        'seq_len': 243,
        'stride': 81,
        'batch_size': 2,  # Small batch per GPU
        'grad_accum_steps': 4,  # Effective batch size = 4 * 4 = 16
        'epochs': 30,
        'lr': 0.0001,
        'diversity_weight': 0.12,
        'patience': 15,
        'workers': 2,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print("\n CONFIGURATION:")
    print("-" * 50)
    for k, v in config.items():
        print(f"  {k:20}: {v}")
    print(f"  Effective batch size: {config['batch_size'] * config['grad_accum_steps']}")
    print()
    
    device = torch.device(config['device'])
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    
    # Load data
    train_dataset = MotionBERTDataset(
        f"{config['data_dir']}/train_2d.npz",
        f"{config['data_dir']}/train_3d.npz",
        seq_len=config['seq_len'],
        stride=config['stride'],
        train=True
    )
    
    test_dataset = MotionBERTDataset(
        f"{config['data_dir']}/valid_2d.npz",
        f"{config['data_dir']}/valid_3d.npz",
        seq_len=config['seq_len'],
        stride=config['stride'],
        train=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config['batch_size'],
        shuffle=True, num_workers=config['workers'], 
        pin_memory=True, drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=config['batch_size'],
        shuffle=False, num_workers=config['workers'], 
        pin_memory=True
    )
    
    print(f"Effective batch size: {config['batch_size']} × {config['grad_accum_steps']} = {config['batch_size'] * config['grad_accum_steps']}")
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}\n")
    
    # Initialize model
    print("Initializing model...")
    model = DSTformer(
        dim_in=2, dim_out=3, dim_feat=512, dim_rep=512,
        depth=5, num_heads=8, mlp_ratio=4.,
        num_joints=17, maxlen=config['seq_len'], drop_path_rate=0.1
    ).to(device)
    print(" Model initialized\n")
    
    # Loss and optimizer
    criterion = DiversityAwareLoss(diversity_weight=config['diversity_weight'])
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'],
        eta_min=config['lr'] * 0.01
    )
    
    # Training history
    history = {
        'epoch': [],
        'train_loss': [],
        'train_mse': [],
        'train_diversity': [],
        'test_p1': [],
        'test_p2': [],
        'test_pck': [],
        'test_auc': [],
        'diversity_ratio': []
    }
    
    best_metrics = {
        'best_epoch': 0,
        'p1': float('inf'),
        'p2': float('inf'),
        'pck': 0.0,
        'auc': 0.0,
        'diversity_ratio': 0.0,
        'per_joint_errors': None
    }
    
    patience_counter = 0
    
    # Training loop
    print("="*80)
    print("STARTING TRAINING")
    print("="*80 + "\n")
    
    for epoch in range(1, config['epochs'] + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"{'='*80}")
        
        # Train
        train_loss, train_mse, train_div = train_epoch(
            model, train_loader, optimizer, criterion, device, 
            epoch, config['grad_accum_steps']
        )
        
        # Evaluate
        p1, p2, pck, auc, per_joint_errors, div_ratio = evaluate(
            model, test_loader, device
        )
        
        # Update LR
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_mse'].append(train_mse)
        history['train_diversity'].append(train_div)
        history['test_p1'].append(p1)
        history['test_p2'].append(p2)
        history['test_pck'].append(pck)
        history['test_auc'].append(auc)
        history['diversity_ratio'].append(div_ratio)
        
        # Summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train: loss={train_loss:.2f}mm, div_loss={train_div:.4f}")
        print(f"  Test: MPJPE={p1:.2f}mm, P-MPJPE={p2:.2f}mm")
        print(f"  PCK={pck:.2f}%, AUC={auc:.4f}")
        print(f"  Diversity ratio: {div_ratio:.2f} (want ~1.0)")
        print(f"  LR: {current_lr:.6f}")
        
        # Check diversity
        if div_ratio < 0.5:
            print(f"    WARNING: Low diversity! Ratio = {div_ratio:.2f}")
        elif div_ratio >= 0.8:
            print(f"   Good diversity! Ratio = {div_ratio:.2f}")
        
        # Save best
        if p1 < best_metrics['p1']:
            best_metrics.update({
                'best_epoch': epoch,
                'p1': p1, 'p2': p2, 'pck': pck, 'auc': auc,
                'diversity_ratio': div_ratio,
                'per_joint_errors': per_joint_errors
            })
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'mpjpe': p1,
                'p_mpjpe': p2,
                'pck': pck,
                'auc': auc,
                'diversity_ratio': div_ratio
            }, os.path.join(config['checkpoint_dir'], 'best_model.pth'))
            print(f" NEW BEST: MPJPE={p1:.2f}mm, Diversity={div_ratio:.2f}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f" No improvement ({patience_counter}/{config['patience']})")

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'mpjpe': p1,
                'p_mpjpe': p2
            }, os.path.join(config['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth'))

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"\n Early stopping at epoch {epoch}")
            break

    # ============================================================================
    # FINAL SAVING AND VISUALIZATION
    # ============================================================================
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE - Saving final results...")
    print(f"{'='*80}")

    # Save training history
    df = pd.DataFrame(history)
    df.to_csv(os.path.join(config['checkpoint_dir'], 'training_history.csv'), index=False)
    print(" Saved training history")

    # Generate comprehensive plots
    plot_comprehensive_results(history, best_metrics['per_joint_errors'], config['checkpoint_dir'])

    # Save final model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_metrics': best_metrics,
        'history': history
    }, os.path.join(config['checkpoint_dir'], 'final_model.pth'))

    # Save training summary
    save_training_summary(config['checkpoint_dir'], history, best_metrics, config)

    # Print final summary
    print_final_summary(history, best_metrics, config['checkpoint_dir'])

def save_training_summary(checkpoint_dir, history, best_metrics, config):
    """Save comprehensive training summary"""
    summary_path = os.path.join(checkpoint_dir, 'training_summary.txt')
    
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MOTIONBERT TRAINING SUMMARY - FINAL CORRECTED VERSION\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("CONFIGURATION:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Data Directory: {config['data_dir']}\n")
        f.write(f"Sequence Length: {config['seq_len']}\n")
        f.write(f"Stride: {config['stride']}\n")
        f.write(f"Batch Size: {config['batch_size']}\n")
        f.write(f"Gradient Accumulation Steps: {config['grad_accum_steps']}\n")
        f.write(f"Effective Batch Size: {config['batch_size'] * config['grad_accum_steps']}\n")
        f.write(f"Learning Rate: {config['lr']}\n")
        f.write(f"Diversity Weight: {config['diversity_weight']}\n")
        f.write(f"Epochs: {config['epochs']}\n")
        f.write(f"Patience: {config['patience']}\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("BEST RESULTS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Best Epoch: {best_metrics['best_epoch']}\n")
        f.write(f"MPJPE (P1): {best_metrics['p1']:.2f} mm\n")
        f.write(f"P-MPJPE (P2): {best_metrics['p2']:.2f} mm\n")
        f.write(f"PCK: {best_metrics['pck']:.2f}%\n")
        f.write(f"AUC: {best_metrics['auc']:.4f}\n")
        f.write(f"Diversity Ratio: {best_metrics['diversity_ratio']:.2f}\n\n")
        
        if best_metrics['per_joint_errors'] is not None:
            f.write("=" * 80 + "\n")
            f.write("PER-JOINT ERRORS (mm)\n")
            f.write("=" * 80 + "\n")
            joint_names = ['Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
                          'Spine', 'Thorax', 'Neck', 'Head', 'LShoulder', 'LElbow', 
                          'LWrist', 'RShoulder', 'RElbow', 'RWrist']
            for i, (name, error) in enumerate(zip(joint_names, best_metrics['per_joint_errors'])):
                f.write(f"{i:2d}. {name:12s}: {error*1000:.2f} mm\n")
            f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("TRAINING PROGRESS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Initial MPJPE: {history['test_p1'][0]:.2f} mm\n")
        f.write(f"Final MPJPE: {history['test_p1'][-1]:.2f} mm\n")
        improvement = ((history['test_p1'][0] - history['test_p1'][-1]) / history['test_p1'][0]) * 100
        f.write(f"Improvement: {improvement:.2f}%\n")
        f.write(f"Final Diversity Ratio: {history['diversity_ratio'][-1]:.2f}\n")
        f.write(f"Training Completed: {len(history['epoch'])}/{config['epochs']} epochs\n")
    
    print(f" Saved training summary to: {summary_path}")

def print_final_summary(history, best_metrics, checkpoint_dir):
    """Print beautiful final summary"""
    
    print("\n" + "=" * 80)
    print(" " * 20 + " MOTIONBERT TRAINING COMPLETED! ")
    print("=" * 80)
    
    print("\n FINAL RESULTS:")
    print("-" * 80)
    print(f"  Best Epoch:          {best_metrics['best_epoch']}")
    print(f"  Best MPJPE (P1):     {best_metrics['p1']:.2f} mm")
    print(f"  Best P-MPJPE (P2):   {best_metrics['p2']:.2f} mm")
    print(f"  Best PCK:            {best_metrics['pck']:.2f}%")
    print(f"  Best AUC:            {best_metrics['auc']:.4f}")
    print(f"  Best Diversity:      {best_metrics['diversity_ratio']:.2f}")
    
    print("\n IMPROVEMENT:")
    print("-" * 80)
    initial_p1 = history['test_p1'][0]
    final_p1 = best_metrics['p1']
    improvement = ((initial_p1 - final_p1) / initial_p1) * 100
    print(f"  Initial MPJPE:       {initial_p1:.2f} mm")
    print(f"  Final MPJPE:         {final_p1:.2f} mm")
    print(f"  Improvement:         {improvement:.2f}%")
    
    diversity_status = " GOOD" if best_metrics['diversity_ratio'] >= 0.8 else "  LOW" if best_metrics['diversity_ratio'] >= 0.5 else " COLLAPSE"
    print(f"  Diversity Status:    {diversity_status}")
    
    print("\n SAVED FILES:")
    print("-" * 80)
    print(f"  ✓ Best model:           {checkpoint_dir}/best_model.pth")
    print(f"  ✓ Final model:          {checkpoint_dir}/final_model.pth")
    print(f"  ✓ Training history:     {checkpoint_dir}/training_history.csv")
    print(f"  ✓ Summary report:       {checkpoint_dir}/training_summary.txt")
    print(f"  ✓ Comprehensive plots:  {checkpoint_dir}/comprehensive_results.png")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()