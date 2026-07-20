#!/usr/bin/env python3
"""
Simple fix: Use your EXISTING train and validation files correctly
You already have the files split, just need to process them with correct paths!
"""

import numpy as np
import pickle
from pathlib import Path
import argparse

def create_motion_clips_from_existing(train_2d_file, train_3d_file,
                                      valid_2d_file, valid_3d_file,
                                      output_dir='data/motion3d',
                                      n_frames=243, stride=81):
    """
    Create motion clips from your EXISTING train and validation files
    
    Args:
        train_2d_file: Path to train_2d_h36m_custom.npz
        train_3d_file: Path to train_3d_h36m.npz
        valid_2d_file: Path to valid_2d_h36m_custom.npz
        valid_3d_file: Path to valid_3d_h36m.npz
        output_dir: Output directory
        n_frames: Frames per clip (default: 243)
        stride: Stride for sliding window (default: 81)
    """
    
    print("="*80)
    print("CREATING MOTION CLIPS FROM EXISTING TRAIN/VALIDATION FILES")
    print("="*80)
    
    # First, verify the files are different
    print("\n[STEP 0] Verifying train and validation are different...")
    
    train_2d = np.load(train_2d_file, allow_pickle=True)['positions_2d'].item()
    valid_2d = np.load(valid_2d_file, allow_pickle=True)['positions_2d'].item()
    
    # Get a sample from each
    train_subject = list(train_2d.keys())[0]
    train_action = list(train_2d[train_subject].keys())[0]
    train_sample = train_2d[train_subject][train_action][0]  # First camera view
    
    valid_subject = list(valid_2d.keys())[0]
    valid_action = list(valid_2d[valid_subject].keys())[0]
    valid_sample = valid_2d[valid_subject][valid_action][0]  # First camera view
    
    print(f"  Train sample: {train_sample[0, 0, :2]}")
    print(f"  Valid sample: {valid_sample[0, 0, :2]}")
    
    are_different = not np.allclose(train_sample[:10], valid_sample[:10])
    
    if are_different:
        print(f"  Train and validation files are DIFFERENT!")
    else:
        print(f"  WARNING: Train and validation appear IDENTICAL!")
        print(f"     Double-check your file paths!")
    
    # Process training data
    print("\n" + "="*80)
    print("[STEP 1] Processing TRAINING data")
    print("="*80)
    
    train_clips, train_n_clips = process_split(
        train_2d_file, train_3d_file,
        f'{output_dir}/CUSTOM-{n_frames}/train',
        'train', n_frames, stride
    )
    
    # Process validation data
    print("\n" + "="*80)
    print("[STEP 2] Processing VALIDATION data")
    print("="*80)
    
    valid_clips, valid_n_clips = process_split(
        valid_2d_file, valid_3d_file,
        f'{output_dir}/CUSTOM-{n_frames}/test',
        'test', n_frames, stride
    )
    
    # Create individual sequence files
    print("\n" + "="*80)
    print("[STEP 3] Creating individual sequence files")
    print("="*80)
    
    train_n_seqs = create_individual_files(
        train_clips,
        f'{output_dir}/CUSTOM-{n_frames}/train'
    )
    
    valid_n_seqs = create_individual_files(
        valid_clips,
        f'{output_dir}/CUSTOM-{n_frames}/test'
    )
    
    # Create consolidated file
    print("\n" + "="*80)
    print("[STEP 4] Creating consolidated dataset file")
    print("="*80)
    
    create_consolidated(
        f'{output_dir}/CUSTOM-{n_frames}/train',
        f'{output_dir}/CUSTOM-{n_frames}/test',
        f'{output_dir}/MB_ft_h36m_custom.pkl'
    )
    
    # Final verification
    print("\n" + "="*80)
    print("[STEP 5] FINAL VERIFICATION")
    print("="*80)
    
    verify_final_output(
        f'{output_dir}/CUSTOM-{n_frames}/train',
        f'{output_dir}/CUSTOM-{n_frames}/test'
    )
    
    # Summary
    print("\n" + "="*80)
    print("COMPLETE!")
    print("="*80)
    
    print(f"\nSummary:")
    print(f"  Train clips: {train_n_clips}")
    print(f"  Validation clips: {valid_n_clips}")
    print(f"  Train sequences: {train_n_seqs}")
    print(f"  Validation sequences: {valid_n_seqs}")
    
    print(f"\n Output files:")
    print(f"  Train directory: {output_dir}/CUSTOM-{n_frames}/train/")
    print(f"  Test directory: {output_dir}/CUSTOM-{n_frames}/test/")
    print(f"  Consolidated: {output_dir}/MB_ft_h36m_custom.pkl")
    
    print(f"\n Next steps:")
    print(f"  1. Delete old checkpoints: rm -rf checkpoint/custom/*")
    print(f"  2. Start training: python train.py --config configs/h36m/custom_config.yaml")


def process_split(split_2d_file, split_3d_file, output_dir, split_name, n_frames, stride):
    """Process one split (train or validation)"""
    
    print(f"\nLoading {split_name} data...")
    print(f"  2D: {split_2d_file}")
    print(f"  3D: {split_3d_file}")
    
    data_2d = np.load(split_2d_file, allow_pickle=True)['positions_2d'].item()
    data_3d = np.load(split_3d_file, allow_pickle=True)['positions_3d'].item()
    
    print(f"  ✓ Loaded {len(data_2d)} subjects")
    
    all_clips_2d = []
    all_clips_3d = []
    
    print(f"\nCreating {n_frames}-frame clips with stride {stride}...")
    
    total_clips = 0
    
    for subject in sorted(data_2d.keys()):
        print(f"\n  Subject {subject}:")
        
        for action in sorted(data_2d[subject].keys()):
            views_2d = data_2d[subject][action]
            sequence_3d = data_3d[subject][action]
            
            # Process each camera view
            for cam_idx, view_2d in enumerate(views_2d):
                total_frames = min(view_2d.shape[0], sequence_3d.shape[0])
                
                # Create overlapping clips
                start_idx = 0
                n_clips = 0
                
                while start_idx + n_frames <= total_frames:
                    clip_2d = view_2d[start_idx:start_idx + n_frames]
                    clip_3d = sequence_3d[start_idx:start_idx + n_frames]
                    
                    all_clips_2d.append(clip_2d)
                    all_clips_3d.append(clip_3d)
                    
                    start_idx += stride
                    n_clips += 1
                
                total_clips += n_clips
                print(f"    {action} Cam{cam_idx}: {n_clips} clips from {total_frames} frames")
    
    # Convert to arrays
    all_clips_2d = np.array(all_clips_2d)
    all_clips_3d = np.array(all_clips_3d)
    
    print(f"\n  ✓ Total clips: {len(all_clips_2d)}")
    print(f"    Shape 2D: {all_clips_2d.shape}")
    print(f"    Shape 3D: {all_clips_3d.shape}")
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_file = output_path / 'MB_ft_h36m_custom.pkl'
    
    split_data = {
        'data_input': all_clips_2d,
        'data_label': all_clips_3d,
    }
    
    with open(output_file, 'wb') as f:
        pickle.dump(split_data, f)
    
    print(f"\n  ✓ Saved to: {output_file}")
    
    return output_file, len(all_clips_2d)


def create_individual_files(clips_file, output_dir):
    """Create individual sequence files"""
    
    print(f"\nCreating individual files in {output_dir}...")
    
    with open(clips_file, 'rb') as f:
        data = pickle.load(f)
    
    data_input = data['data_input']
    data_label = data['data_label']
    n_sequences = data_input.shape[0]
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Valid H36M camera IDs
    valid_cameras = ['54138969', '55011271', '58860488', '60457274']
    
    for i in range(n_sequences):
        seq_input = data_input[i]
        seq_label = data_label[i]
        seq_len = seq_input.shape[0]
        
        # Add metadata
        camera_id = valid_cameras[i % 4]
        
        seq_data = {
            'data_input': seq_input,
            'data_label': seq_label,
            'camera_name': np.array([camera_id] * seq_len),
            'action': np.array([f'action_{i % 15}'] * seq_len),
            'source': np.array([f'S1_act_{i % 15:02d}_subact_01'] * seq_len),
            '2.5d_factor': np.ones(seq_len),
            'joints_2.5d_image': seq_label.copy(),
        }
        
        output_file = output_path / f"sequence_{i:04d}.pkl"
        with open(output_file, 'wb') as f:
            pickle.dump(seq_data, f)
        
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Created {i + 1}/{n_sequences} files...")
    
    print(f"  ✓ All {n_sequences} files created")
    
    return n_sequences


def create_consolidated(train_dir, test_dir, output_file):
    """Create consolidated dataset file"""
    
    print(f"\nCreating consolidated file: {output_file}")
    
    dataset = {
        'train': {
            'joints_2d': [],
            'joints_3d': [],
            'camera_name': [],
            'action': [],
            'source': [],
            '2.5d_factor': [],
            'joints_2.5d_image': [],
        },
        'test': {
            'joints_2d': [],
            'joints_3d': [],
            'camera_name': [],
            'action': [],
            'source': [],
            '2.5d_factor': [],
            'joints_2.5d_image': [],
        }
    }
    
    # Process train
    print(f"  Processing train sequences...")
    train_files = sorted(Path(train_dir).glob("sequence_*.pkl"))
    
    for seq_file in train_files:
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        dataset['train']['joints_2d'].append(data['data_input'])
        dataset['train']['joints_3d'].append(data['data_label'])
        dataset['train']['camera_name'].extend(data['camera_name'])
        dataset['train']['action'].extend(data['action'])
        dataset['train']['source'].extend(data['source'])
        dataset['train']['2.5d_factor'].append(data['2.5d_factor'])
        dataset['train']['joints_2.5d_image'].append(data['joints_2.5d_image'])
    
    # Convert to arrays
    for key in ['joints_2d', 'joints_3d', '2.5d_factor', 'joints_2.5d_image']:
        dataset['train'][key] = np.concatenate(dataset['train'][key], axis=0)
    for key in ['camera_name', 'action', 'source']:
        dataset['train'][key] = np.array(dataset['train'][key])
    
    print(f"    ✓ Train: {dataset['train']['joints_2d'].shape[0]} frames")
    
    # Process test
    print(f"  Processing test sequences...")
    test_files = sorted(Path(test_dir).glob("sequence_*.pkl"))
    
    for seq_file in test_files:
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        dataset['test']['joints_2d'].append(data['data_input'])
        dataset['test']['joints_3d'].append(data['data_label'])
        dataset['test']['camera_name'].extend(data['camera_name'])
        dataset['test']['action'].extend(data['action'])
        dataset['test']['source'].extend(data['source'])
        dataset['test']['2.5d_factor'].append(data['2.5d_factor'])
        dataset['test']['joints_2.5d_image'].append(data['joints_2.5d_image'])
    
    # Convert to arrays
    for key in ['joints_2d', 'joints_3d', '2.5d_factor', 'joints_2.5d_image']:
        dataset['test'][key] = np.concatenate(dataset['test'][key], axis=0)
    for key in ['camera_name', 'action', 'source']:
        dataset['test'][key] = np.array(dataset['test'][key])
    
    print(f"    ✓ Test: {dataset['test']['joints_2d'].shape[0]} frames")
    
    # Save
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"  ✓ Saved consolidated file")


def verify_final_output(train_dir, test_dir):
    """Verify the final output"""
    
    print("\nVerifying final output...")
    
    # Load first sequence from each
    train_files = sorted(Path(train_dir).glob("sequence_*.pkl"))
    test_files = sorted(Path(test_dir).glob("sequence_*.pkl"))
    
    with open(train_files[0], 'rb') as f:
        train_sample = pickle.load(f)
    
    with open(test_files[0], 'rb') as f:
        test_sample = pickle.load(f)
    
    print(f"\n  Train sample:")
    print(f"    Shape: {train_sample['data_input'].shape}")
    print(f"    First value: {train_sample['data_input'][0, 0, :2]}")
    
    print(f"\n  Test sample:")
    print(f"    Shape: {test_sample['data_input'].shape}")
    print(f"    First value: {test_sample['data_input'][0, 0, :2]}")
    
    are_different = not np.allclose(
        train_sample['data_input'][:10],
        test_sample['data_input'][:10]
    )
    
    print()
    if are_different:
        print("   VERIFICATION PASSED: Train and test are DIFFERENT!")
    else:
        print("   VERIFICATION FAILED: Train and test are IDENTICAL!")
        print("     Something went wrong - check your input files!")


def main():
    parser = argparse.ArgumentParser(
        description='Create motion clips from existing train/validation files'
    )
    
    parser.add_argument('--train-2d', type=str, required=True,
                       help='Path to train_2d_h36m_custom.npz')
    parser.add_argument('--train-3d', type=str, required=True,
                       help='Path to train_3d_h36m.npz')
    parser.add_argument('--valid-2d', type=str, required=True,
                       help='Path to valid_2d_h36m_custom.npz')
    parser.add_argument('--valid-3d', type=str, required=True,
                       help='Path to valid_3d_h36m.npz')
    parser.add_argument('--output-dir', type=str, default='data/motion3d',
                       help='Output directory (default: data/motion3d)')
    parser.add_argument('--n-frames', type=int, default=243,
                       help='Frames per clip (default: 243)')
    parser.add_argument('--stride', type=int, default=81,
                       help='Stride for sliding window (default: 81)')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print(" "*15 + "USING EXISTING TRAIN/VALIDATION FILES")
    print("="*80)
    
    print("\nInput files:")
    print(f"  Train 2D: {args.train_2d}")
    print(f"  Train 3D: {args.train_3d}")
    print(f"  Valid 2D: {args.valid_2d}")
    print(f"  Valid 3D: {args.valid_3d}")
    
    print(f"\nConfiguration:")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Frames per clip: {args.n_frames}")
    print(f"  Stride: {args.stride}")
    
    # Verify files exist
    for filepath in [args.train_2d, args.train_3d, args.valid_2d, args.valid_3d]:
        if not Path(filepath).exists():
            print(f"\n ERROR: File not found: {filepath}")
            return 1
    
    try:
        create_motion_clips_from_existing(
            args.train_2d, args.train_3d,
            args.valid_2d, args.valid_3d,
            args.output_dir,
            args.n_frames, args.stride
        )
        
        return 0
        
    except Exception as e:
        print(f"\n ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())