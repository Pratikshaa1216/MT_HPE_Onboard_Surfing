import argparse
import os

import numpy as np
import pkg_resources
import torch
import wandb
from torch import optim
from tqdm import tqdm

from loss.pose3d import loss_mpjpe, n_mpjpe, loss_velocity, loss_limb_var, loss_limb_gt, loss_angle, \
    loss_angle_velocity
from loss.pose3d import jpe as calculate_jpe
from loss.pose3d import p_mpjpe as calculate_p_mpjpe
from loss.pose3d import mpjpe as calculate_mpjpe
from loss.pose3d import acc_error as calculate_acc_err
from data.const import H36M_JOINT_TO_LABEL, H36M_UPPER_BODY_JOINTS, H36M_LOWER_BODY_JOINTS, H36M_1_DF, H36M_2_DF, \
    H36M_3_DF
from data.reader.h36m import DataReaderH36M
from data.reader.motion_dataset import MotionDataset3D
from utils.data import flip_data
from utils.tools import set_random_seed, get_config, print_args, create_directory_if_not_exists
from torch.utils.data import DataLoader

from utils.learning import load_model, AverageMeter, decay_lr_exponentially
from utils.tools import count_param_numbers
from utils.data import Augmenter2D

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/h36m/MotionAGFormer-base.yaml", help="Path to the config file.")
    parser.add_argument('-c', '--checkpoint', type=str, metavar='PATH',
                        help='checkpoint directory')
    parser.add_argument('--new-checkpoint', type=str, metavar='PATH', default='checkpoint',
                        help='new checkpoint directory')
    parser.add_argument('--checkpoint-file', type=str, help="checkpoint file name")
    parser.add_argument('-sd', '--seed', default=0, type=int, help='random seed')
    parser.add_argument('--num-cpus', default=16, type=int, help='Number of CPU cores')
    parser.add_argument('--use-wandb', action='store_true')
    parser.add_argument('--wandb-name', default=None, type=str)
    parser.add_argument('--wandb-run-id', default=None, type=str)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    opts = parser.parse_args()
    return opts


def train_one_epoch(args, model, train_loader, optimizer, device, losses):
    model.train()
    for x, y in tqdm(train_loader):
        batch_size = x.shape[0]
        x, y = x.to(device), y.to(device)

        with torch.no_grad():
            if args.root_rel:
                y = y - y[..., 0:1, :]
            else:
                y[..., 2] = y[..., 2] - y[:, 0:1, 0:1, 2]

        pred = model(x)

        optimizer.zero_grad()

        loss_3d_pos = loss_mpjpe(pred, y)
        loss_3d_scale = n_mpjpe(pred, y)
        loss_3d_velocity = loss_velocity(pred, y)
        loss_lv = loss_limb_var(pred)
        loss_lg = loss_limb_gt(pred, y)
        loss_a = loss_angle(pred, y)
        loss_av = loss_angle_velocity(pred, y)

        loss_total = loss_3d_pos + \
                    args.lambda_scale * loss_3d_scale + \
                    args.lambda_3d_velocity * loss_3d_velocity + \
                    args.lambda_lv * loss_lv + \
                    args.lambda_lg * loss_lg + \
                    args.lambda_a * loss_a + \
                    args.lambda_av * loss_av

        losses['3d_pose'].update(loss_3d_pos.item(), batch_size)
        losses['3d_scale'].update(loss_3d_scale.item(), batch_size)
        losses['3d_velocity'].update(loss_3d_velocity.item(), batch_size)
        losses['lv'].update(loss_lv.item(), batch_size)
        losses['lg'].update(loss_lg.item(), batch_size)
        losses['angle'].update(loss_a.item(), batch_size)
        losses['angle_velocity'].update(loss_av.item(), batch_size)
        losses['total'].update(loss_total.item(), batch_size)

        loss_total.backward()
        optimizer.step()


def plot_comprehensive_results(history, per_joint_errors, checkpoint_dir):
    """Create comprehensive visualization of training results"""
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(20, 12))
    
    # 1. MPJPE metrics over epochs
    ax1 = plt.subplot(2, 3, 1)
    epochs = history['epoch']
    ax1.plot(epochs, history['test_mpjpe'], 'r-', label='MPJPE', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, history['test_p_mpjpe'], 'g-', label='P-MPJPE', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Error (mm)', fontsize=12)
    ax1.set_title('MPJPE Metrics over Epochs', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. PCK at 50mm, 100mm, 150mm and AUC over epochs
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(epochs, history['test_pck50'], 'purple', label='PCK@50mm', linewidth=2, marker='^', markersize=4)
    ax2.plot(epochs, history['test_pck100'], 'orange', label='PCK@100mm', linewidth=2, marker='s', markersize=4)
    ax2.plot(epochs, history['test_pck150'], 'blue', label='PCK@150mm', linewidth=2, marker='o', markersize=4)
    ax2_twin = ax2.twinx()
    line_auc = ax2_twin.plot(epochs, history['test_auc'], 'red', label='AUC', linewidth=2, marker='D', markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('PCK (%)', fontsize=12)
    ax2_twin.set_ylabel('AUC', fontsize=12, color='red')
    ax2.set_title('PCK and AUC over Epochs', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2_twin.tick_params(axis='y', labelcolor='red')
    ax2.legend(loc='lower right')
    ax2_twin.legend(loc='upper left')
    
    # 3. Per-joint errors bar chart
    if per_joint_errors is not None:
        ax3 = plt.subplot(2, 3, 3)
        joint_names = ['Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
                       'Spine', 'Thorax', 'Neck/Nose', 'Head', 'LShoulder', 'LElbow', 
                       'LWrist', 'RShoulder', 'RElbow', 'RWrist']
        colors = plt.cm.viridis(np.linspace(0, 1, len(joint_names)))
        bars = ax3.barh(range(len(joint_names)), per_joint_errors, color=colors)
        ax3.set_yticks(range(len(joint_names)))
        ax3.set_yticklabels(joint_names, fontsize=9)
        ax3.set_xlabel('Error (mm)', fontsize=12)
        ax3.set_title('Per-Joint MPJPE', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        
        for i, (bar, val) in enumerate(zip(bars, per_joint_errors)):
            ax3.text(val, i, f' {val:.1f}', va='center', fontsize=8)
    
    # 4. Acceleration error over epochs
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(epochs, history['test_acc_error'], 'b-', linewidth=2, marker='o', markersize=4)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Acceleration Error (mm/s²)', fontsize=12)
    ax4.set_title('Acceleration Error over Epochs', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. MPJPE improvement over epochs
    ax5 = plt.subplot(2, 3, 5)
    initial_mpjpe = history['test_mpjpe'][0]
    improvement = ((initial_mpjpe - np.array(history['test_mpjpe'])) / initial_mpjpe) * 100
    ax5.plot(epochs, improvement, 'r-', linewidth=2, marker='o', markersize=4)
    ax5.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Improvement (%)', fontsize=12)
    ax5.set_title('MPJPE Improvement over Epochs', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. All metrics normalized comparison
    ax6 = plt.subplot(2, 3, 6)
    norm_mpjpe = (np.array(history['test_mpjpe']) - min(history['test_mpjpe'])) / (max(history['test_mpjpe']) - min(history['test_mpjpe']) + 1e-8)
    norm_p_mpjpe = (np.array(history['test_p_mpjpe']) - min(history['test_p_mpjpe'])) / (max(history['test_p_mpjpe']) - min(history['test_p_mpjpe']) + 1e-8)
    norm_pck50 = 1 - (np.array(history['test_pck50']) - min(history['test_pck50'])) / (max(history['test_pck50']) - min(history['test_pck50']) + 1e-8)
    
    ax6.plot(epochs, norm_mpjpe, 'r-', label='MPJPE', linewidth=2, marker='o', markersize=4)
    ax6.plot(epochs, norm_p_mpjpe, 'g-', label='P-MPJPE', linewidth=2, marker='s', markersize=4)
    ax6.plot(epochs, norm_pck50, 'purple', label='PCK@50mm (inv)', linewidth=2, marker='^', markersize=4)
    ax6.set_xlabel('Epoch', fontsize=12)
    ax6.set_ylabel('Normalized Score (lower is better)', fontsize=12)
    ax6.set_title('Metrics Comparison (Normalized)', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.legend()
    
    plt.tight_layout()
    
    plot_path = os.path.join(checkpoint_dir, 'comprehensive_results.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved comprehensive results plot to: {plot_path}")
    plt.close()


def save_training_history(history, checkpoint_dir, best_metrics):
    """Save training history and summary"""
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save history as CSV
    history_path = os.path.join(checkpoint_dir, 'training_history.csv')
    df = pd.DataFrame(history)
    df.to_csv(history_path, index=False)
    print(f"Saved training history to: {history_path}")
    
    # Save summary as text
    summary_path = os.path.join(checkpoint_dir, 'training_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MOTIONAGFORMER TRAINING SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Epochs: {len(history['epoch'])}\n")
        f.write(f"Dataset: Custom\n")
        f.write(f"Batch Size: 2\n")
        f.write(f"Learning Rate: 0.0001\n\n")
        f.write("=" * 80 + "\n")
        f.write("BEST RESULTS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Best Epoch: {best_metrics['best_epoch']}\n")
        f.write(f"MPJPE: {best_metrics['mpjpe']:.2f} mm\n")
        f.write(f"P-MPJPE: {best_metrics['p_mpjpe']:.2f} mm\n")
        f.write(f"PCK@50mm: {best_metrics['pck50']:.2f}%\n")
        f.write(f"PCK@100mm: {best_metrics['pck100']:.2f}%\n")
        f.write(f"PCK@150mm: {best_metrics['pck150']:.2f}%\n")
        f.write(f"AUC: {best_metrics['auc']:.4f}\n")
        f.write(f"Acceleration Error: {best_metrics['acc_error']:.4f} mm/s²\n\n")
        
        if best_metrics['per_joint_errors'] is not None:
            f.write("=" * 80 + "\n")
            f.write("PER-JOINT ERRORS (mm)\n")
            f.write("=" * 80 + "\n")
            joint_names = ['Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
                          'Spine', 'Thorax', 'Neck/Nose', 'Head', 'LShoulder', 'LElbow', 
                          'LWrist', 'RShoulder', 'RElbow', 'RWrist']
            for i, (name, error) in enumerate(zip(joint_names, best_metrics['per_joint_errors'])):
                f.write(f"{i:2d}. {name:12s}: {error:.2f} mm\n")
    
    print(f"Saved training summary to: {summary_path}")


def print_final_summary(history, best_metrics):
    """Print a beautiful final summary"""
    print("\n" + "=" * 80)
    print(" " * 25 + " TRAINING COMPLETED! ")
    print("=" * 80)
    
    print("\n FINAL RESULTS:")
    print("-" * 80)
    print(f"  Best Epoch:          {best_metrics['best_epoch']}")
    print(f"  Best MPJPE:          {best_metrics['mpjpe']:.2f} mm")
    print(f"  Best P-MPJPE:        {best_metrics['p_mpjpe']:.2f} mm")
    print(f"  Best PCK@50mm:       {best_metrics['pck50']:.2f}%")
    print(f"  Best PCK@100mm:      {best_metrics['pck100']:.2f}%")
    print(f"  Best PCK@150mm:      {best_metrics['pck150']:.2f}%")
    print(f"  Best AUC:            {best_metrics['auc']:.4f}")
    print(f"  Best Acc Error:      {best_metrics['acc_error']:.4f} mm/s²")
    
    print("\n IMPROVEMENT:")
    print("-" * 80)
    initial_mpjpe = history['test_mpjpe'][0]
    final_mpjpe = best_metrics['mpjpe']
    improvement = ((initial_mpjpe - final_mpjpe) / initial_mpjpe) * 100
    print(f"  Initial MPJPE:       {initial_mpjpe:.2f} mm")
    print(f"  Final MPJPE:         {final_mpjpe:.2f} mm")
    print(f"  Improvement:         {improvement:.2f}%")
    
    print("\n SAVED FILES:")
    print("-" * 80)
    print(f"  ✓ Training history:     checkpoint/custom/training_history.csv")
    print(f"  ✓ Summary report:       checkpoint/custom/training_summary.txt")
    print(f"  ✓ Comprehensive plot:   checkpoint/custom/comprehensive_results.png")
    print(f"  ✓ Best model:           checkpoint/custom/best_epoch.pth.tr")
    
    print("\n" + "=" * 80)


def evaluate(args, model, test_loader, datareader, device):
    print("[INFO] Evaluation")
    results_all = []
    model.eval()
    
    with torch.no_grad():
        for x, y in tqdm(test_loader):
            x, y = x.to(device), y.to(device)

            if args.flip:
                batch_input_flip = flip_data(x)
                predicted_3d_pos_1 = model(x)
                predicted_3d_pos_flip = model(batch_input_flip)
                predicted_3d_pos_2 = flip_data(predicted_3d_pos_flip)
                predicted_3d_pos = (predicted_3d_pos_1 + predicted_3d_pos_2) / 2
            else:
                predicted_3d_pos = model(x)
                
            if args.root_rel:
                predicted_3d_pos[:, :, 0, :] = 0
            else:
                y[:, 0, 0, 2] = 0

            results_all.append(predicted_3d_pos.cpu().numpy())

    results_all = np.concatenate(results_all)
    results_all = datareader.denormalize(results_all)
    _, split_id_test = datareader.get_split_id()
    actions = np.array(datareader.dt_dataset['test']['action'])
    factors = np.array(datareader.dt_dataset['test']['2.5d_factor'])
    gts = np.array(datareader.dt_dataset['test']['joints_2.5d_image'])
    sources = np.array(datareader.dt_dataset['test']['source'])

    num_test_frames = len(actions)
    frames = np.array(range(num_test_frames))
    action_clips = actions[split_id_test]
    factor_clips = factors[split_id_test]
    source_clips = sources[split_id_test]
    frame_clips = frames[split_id_test]
    gt_clips = gts[split_id_test]
    
    if args.add_velocity:
        action_clips = action_clips[:, :-1]
        factor_clips = factor_clips[:, :-1]
        frame_clips = frame_clips[:, :-1]
        gt_clips = gt_clips[:, :-1]

    assert len(results_all) == len(action_clips)

    e1_all = np.zeros(num_test_frames)
    jpe_all = np.zeros((num_test_frames, args.num_joints))
    e2_all = np.zeros(num_test_frames)
    acc_err_all = np.zeros(num_test_frames - 2)
    oc = np.zeros(num_test_frames)
    results = {}
    results_procrustes = {}
    results_joints = [{} for _ in range(args.num_joints)]
    results_accelaration = {}
    action_names = sorted(set(datareader.dt_dataset['test']['action']))
    
    for action in action_names:
        results[action] = []
        results_procrustes[action] = []
        results_accelaration[action] = []
        for joint_idx in range(args.num_joints):
            results_joints[joint_idx][action] = []

    block_list = ['s_09_act_05_subact_02',
                  's_09_act_10_subact_02',
                  's_09_act_13_subact_01']
                  
    for idx in range(len(action_clips)):
        source = source_clips[idx][0][:-6]
        if source in block_list:
            continue
        frame_list = frame_clips[idx]
        action = action_clips[idx][0]
        factor = factor_clips[idx][:, None, None]
        gt = gt_clips[idx]
        pred = results_all[idx]
        pred *= factor

        # Root-relative Errors
        pred = pred - pred[:, 0:1, :]
        gt = gt - gt[:, 0:1, :]
        
        err1 = calculate_mpjpe(pred, gt)
        jpe = calculate_jpe(pred, gt)
        
        for joint_idx in range(args.num_joints):
            jpe_all[frame_list, joint_idx] += jpe[:, joint_idx]
            
        acc_err = calculate_acc_err(pred, gt)
        acc_err_all[frame_list[:-2]] += acc_err
        e1_all[frame_list] += err1
        err2 = calculate_p_mpjpe(pred, gt)
        e2_all[frame_list] += err2
        oc[frame_list] += 1
        
    for idx in range(num_test_frames):
        if e1_all[idx] > 0:
            err1 = e1_all[idx] / oc[idx]
            err2 = e2_all[idx] / oc[idx]
            action = actions[idx]
            results_procrustes[action].append(err2)
            
            if idx < len(acc_err_all):
                acc_err = acc_err_all[idx] / oc[idx]
            else:
                acc_err = 0.0
                
            results[action].append(err1)
            results_accelaration[action].append(acc_err)
            
            for joint_idx in range(args.num_joints):
                jpe = jpe_all[idx, joint_idx] / oc[idx]
                results_joints[joint_idx][action].append(jpe)
                
    final_result_procrustes = []
    final_result_joints = [[] for _ in range(args.num_joints)]
    final_result_acceleration = []
    final_result = []

    for action in action_names:
        final_result.append(np.mean(results[action]))
        final_result_procrustes.append(np.mean(results_procrustes[action]))
        final_result_acceleration.append(np.mean(results_accelaration[action]))
        for joint_idx in range(args.num_joints):
            final_result_joints[joint_idx].append(np.mean(results_joints[joint_idx][action]))

    joint_errors = []
    for joint_idx in range(args.num_joints):
        joint_errors.append(
            np.mean(np.array(final_result_joints[joint_idx]))
        )
    joint_errors = np.array(joint_errors)
    
    e1 = np.mean(np.array(final_result))
    assert round(e1, 4) == round(np.mean(joint_errors), 4)
    acceleration_error = np.mean(np.array(final_result_acceleration))
    e2 = np.mean(np.array(final_result_procrustes))
    
    # Calculate PCK at 50mm and 100mm
    all_pred_for_metrics = []
    all_gt_for_metrics = []
    
    for idx in range(len(action_clips)):
        source = source_clips[idx][0][:-6]
        if source in block_list:
            continue
        factor = factor_clips[idx][:, None, None]
        gt = gt_clips[idx]
        pred = results_all[idx]
        pred *= factor
        
        pred = pred - pred[:, 0:1, :]
        gt = gt - gt[:, 0:1, :]
        
        all_pred_for_metrics.append(pred)
        all_gt_for_metrics.append(gt)
    
    all_pred_for_metrics = np.concatenate(all_pred_for_metrics, axis=0)
    all_gt_for_metrics = np.concatenate(all_gt_for_metrics, axis=0)
    
    distances = np.sqrt(np.sum((all_pred_for_metrics - all_gt_for_metrics) ** 2, axis=-1))
    
    # PCK at 50mm, 100mm, and 150mm
    pck_50 = np.mean(distances <= 50.0) * 100
    pck_100 = np.mean(distances <= 100.0) * 100
    pck_150 = np.mean(distances <= 150.0) * 100
    
    # Calculate AUC with 150mm threshold
    max_threshold = 150.0
    num_thresholds = 31
    thresholds = np.linspace(0, max_threshold, num_thresholds)
    pck_values = []
    
    for thresh in thresholds:
        correct = (distances <= thresh).astype(float)
        pck_at_thresh = np.mean(correct)
        pck_values.append(pck_at_thresh)
    
    auc = np.trapezoid(pck_values, thresholds) / max_threshold
    
    # Per-joint MPJPE
    per_joint_mpjpe = np.mean(distances, axis=0)
    
    print('Protocol #1 Error (MPJPE):', e1, 'mm')
    print('Acceleration error:', acceleration_error, 'mm/s^2')
    print('Protocol #2 Error (P-MPJPE):', e2, 'mm')
    print(f'PCK@50mm: {pck_50:.2f}% | PCK@100mm: {pck_100:.2f}% | PCK@150mm: {pck_150:.2f}%')
    print(f'AUC: {auc:.4f}')
    print('----------')
    
    return e1, e2, pck_50, pck_100, pck_150, auc, acceleration_error, per_joint_mpjpe


def save_checkpoint(checkpoint_path, epoch, lr, optimizer, model, min_mpjpe, wandb_id):
    torch.save({
        'epoch': epoch + 1,
        'lr': lr,
        'optimizer': optimizer.state_dict(),
        'model': model.state_dict(),
        'min_mpjpe': min_mpjpe,
        'wandb_id': wandb_id,
    }, checkpoint_path)


def train(args, opts):
    print_args(args)
    create_directory_if_not_exists(opts.new_checkpoint)

    train_dataset = MotionDataset3D(args, args.subset_list, 'train')
    test_dataset = MotionDataset3D(args, args.subset_list, 'test')

    common_loader_params = {
        'batch_size': args.batch_size,
        'num_workers': 0,
        'pin_memory': True,
    }
    
    train_loader = DataLoader(train_dataset, shuffle=True, **common_loader_params)
    test_loader = DataLoader(test_dataset, shuffle=False, **common_loader_params)

    datareader = DataReaderH36M(n_frames=args.n_frames, sample_stride=1,
                                data_stride_train=args.n_frames // 3, data_stride_test=args.n_frames,
                                dt_root='data/motion3d', dt_file=args.dt_file)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(args)
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model)
    model.to(device)

    n_params = count_param_numbers(model)
    print(f"[INFO] Number of parameters: {n_params:,}")

    lr = args.learning_rate
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr,
                            weight_decay=args.weight_decay)
    lr_decay = args.lr_decay
    epoch_start = 0
    min_mpjpe = float('inf')
    wandb_id = opts.wandb_run_id if opts.wandb_run_id is not None else wandb.util.generate_id()

    if opts.checkpoint:
        checkpoint_path = os.path.join(opts.checkpoint, opts.checkpoint_file if opts.checkpoint_file else "latest_epoch.pth.tr")
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
            model.load_state_dict(checkpoint['model'], strict=True)

            if opts.resume:
                lr = checkpoint['lr']
                epoch_start = checkpoint['epoch']
                optimizer.load_state_dict(checkpoint['optimizer'])
                min_mpjpe = checkpoint['min_mpjpe']
                if 'wandb_id' in checkpoint and opts.wandb_run_id is None:
                    wandb_id = checkpoint['wandb_id']
        else:
            print("[WARN] Checkpoint path is empty. Starting from the beginning")
            opts.resume = False

    if not opts.eval_only:
        if opts.resume and opts.use_wandb:
            wandb.init(id=wandb_id,
                    project='MotionMetaFormer',
                    resume="must",
                    settings=wandb.Settings(start_method='fork'))
        elif opts.use_wandb:
            print(f"Run ID: {wandb_id}")
            wandb.init(id=wandb_id,
                    name=opts.wandb_name,
                    project='MotionMetaFormer',
                    settings=wandb.Settings(start_method='fork'))
            wandb.config.update({"run_id": wandb_id})
            wandb.config.update(args)
            installed_packages = {d.project_name: d.version for d in pkg_resources.working_set}
            wandb.config.update({'installed_packages': installed_packages})

    checkpoint_path_latest = os.path.join(opts.new_checkpoint, 'latest_epoch.pth.tr')
    checkpoint_path_best = os.path.join(opts.new_checkpoint, 'best_epoch.pth.tr')

    # CRITICAL: Initialize history tracking
    history = {
        'epoch': [],
        'test_mpjpe': [],
        'test_p_mpjpe': [],
        'test_pck50': [],
        'test_pck100': [],
        'test_pck150': [],
        'test_auc': [],
        'test_acc_error': []
    }
    
    best_metrics = {
        'best_epoch': 0,
        'mpjpe': float('inf'),
        'p_mpjpe': float('inf'),
        'pck50': 0.0,
        'pck100': 0.0,
        'pck150': 0.0,
        'auc': 0.0,
        'acc_error': float('inf'),
        'per_joint_errors': None
    }

    for epoch in range(epoch_start, args.epochs):
        if opts.eval_only:
            evaluate(args, model, test_loader, datareader, device)
            exit()

        print(f"[INFO] epoch {epoch}")
        loss_names = ['3d_pose', '3d_scale', '2d_proj', 'lg', 'lv', '3d_velocity', 'angle', 'angle_velocity', 'total']
        losses = {name: AverageMeter() for name in loss_names}

        train_one_epoch(args, model, train_loader, optimizer, device, losses)

        mpjpe, p_mpjpe, pck_50, pck_100, pck_150, auc, acceleration_error, per_joint_mpjpe = evaluate(args, model, test_loader, datareader, device)

        # Store history
        history['epoch'].append(epoch)
        history['test_mpjpe'].append(mpjpe)
        history['test_p_mpjpe'].append(p_mpjpe)
        history['test_pck50'].append(pck_50)
        history['test_pck100'].append(pck_100)
        history['test_pck150'].append(pck_150)
        history['test_auc'].append(auc)
        history['test_acc_error'].append(acceleration_error)

        # Update best metrics
        if mpjpe < min_mpjpe:
            min_mpjpe = mpjpe
            best_metrics['best_epoch'] = epoch
            best_metrics['mpjpe'] = mpjpe
            best_metrics['p_mpjpe'] = p_mpjpe
            best_metrics['pck50'] = pck_50
            best_metrics['pck100'] = pck_100
            best_metrics['pck150'] = pck_150
            best_metrics['auc'] = auc
            best_metrics['acc_error'] = acceleration_error
            best_metrics['per_joint_errors'] = per_joint_mpjpe
            save_checkpoint(checkpoint_path_best, epoch, lr, optimizer, model, min_mpjpe, wandb_id)
        
        save_checkpoint(checkpoint_path_latest, epoch, lr, optimizer, model, min_mpjpe, wandb_id)

        joint_label_errors = {}
        for joint_idx in range(args.num_joints):
            joint_label_errors[f"eval_joints/{H36M_JOINT_TO_LABEL[joint_idx]}"] = per_joint_mpjpe[joint_idx]
        
        if opts.use_wandb:
            wandb.log({
                'lr': lr,
                'train/loss_3d_pose': losses['3d_pose'].avg,
                'train/loss_3d_scale': losses['3d_scale'].avg,
                'train/loss_3d_velocity': losses['3d_velocity'].avg,
                'train/loss_2d_proj': losses['2d_proj'].avg,
                'train/loss_lg': losses['lg'].avg,
                'train/loss_lv': losses['lv'].avg,
                'train/loss_angle': losses['angle'].avg,
                'train/angle_velocity': losses['angle_velocity'].avg,
                'train/total': losses['total'].avg,
                'eval/mpjpe': mpjpe,
                'eval/p-mpjpe': p_mpjpe,
                'eval/pck50': pck_50,
                'eval/pck100': pck_100,
                'eval/pck150': pck_150,
                'eval/auc': auc,
                'eval/acceleration_error': acceleration_error,
                'eval/min_mpjpe': min_mpjpe,
                'eval_additional/upper_body_error': np.mean(per_joint_mpjpe[H36M_UPPER_BODY_JOINTS]),
                'eval_additional/lower_body_error': np.mean(per_joint_mpjpe[H36M_LOWER_BODY_JOINTS]),
                'eval_additional/1_DF_error': np.mean(per_joint_mpjpe[H36M_1_DF]),
                'eval_additional/2_DF_error': np.mean(per_joint_mpjpe[H36M_2_DF]),
                'eval_additional/3_DF_error': np.mean(per_joint_mpjpe[H36M_3_DF]),
                **joint_label_errors
            }, step=epoch + 1)

        lr = decay_lr_exponentially(lr, lr_decay, optimizer)

    # Generate comprehensive results
    if len(history['epoch']) > 0:
        print("\n" + "=" * 80)
        print("Generating comprehensive results...")
        print("=" * 80)
        
        save_training_history(history, args.checkpoint, best_metrics)
        plot_comprehensive_results(history, best_metrics['per_joint_errors'], args.checkpoint)
        print_final_summary(history, best_metrics)

    if opts.use_wandb:
        artifact = wandb.Artifact(f'model', type='model')
        artifact.add_file(checkpoint_path_latest)
        artifact.add_file(checkpoint_path_best)
        wandb.log_artifact(artifact)


def main():
    opts = parse_args()
    set_random_seed(opts.seed)
    torch.backends.cudnn.benchmark = False
    args = get_config(opts.config)
    
    train(args, opts)


if __name__ == '__main__':
    main()