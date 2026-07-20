#!/usr/bin/env python3
"""
Create consolidated dataset file for H36M DataReader
This file is used for evaluation, separate from individual sequence files
"""

import pickle
import numpy as np
from pathlib import Path

def create_consolidated_dataset(train_dir, test_dir, output_file):
    """
    Create consolidated dataset file from individual sequences
    
    Args:
        train_dir: Directory with train sequences
        test_dir: Directory with test sequences
        output_file: Output file path for consolidated dataset
    """
    
    print("="*70)
    print("CREATING CONSOLIDATED DATASET FILE")
    print("="*70)
    
    # Initialize dataset structure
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
    
    # Process train split
    print("\nProcessing TRAIN split...")
    train_files = sorted(Path(train_dir).glob("sequence_*.pkl"))
    print(f"Found {len(train_files)} train sequences")
    
    for seq_file in train_files:
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        # Add to consolidated dataset
        dataset['train']['joints_2d'].append(data['data_input'])
        dataset['train']['joints_3d'].append(data['data_label'])
        dataset['train']['camera_name'].extend(data['camera_name'])
        dataset['train']['action'].extend(data['action'])
        dataset['train']['source'].extend(data['source'])
        dataset['train']['2.5d_factor'].append(data['2.5d_factor'])
        dataset['train']['joints_2.5d_image'].append(data['joints_2.5d_image'])
    
    # Convert lists to arrays
    dataset['train']['joints_2d'] = np.concatenate(dataset['train']['joints_2d'], axis=0)
    dataset['train']['joints_3d'] = np.concatenate(dataset['train']['joints_3d'], axis=0)
    dataset['train']['camera_name'] = np.array(dataset['train']['camera_name'])
    dataset['train']['action'] = np.array(dataset['train']['action'])
    dataset['train']['source'] = np.array(dataset['train']['source'])
    dataset['train']['2.5d_factor'] = np.concatenate(dataset['train']['2.5d_factor'], axis=0)
    dataset['train']['joints_2.5d_image'] = np.concatenate(dataset['train']['joints_2.5d_image'], axis=0)
    
    print(f"✓ Train data consolidated:")
    print(f"  joints_2d: {dataset['train']['joints_2d'].shape}")
    print(f"  joints_3d: {dataset['train']['joints_3d'].shape}")
    print(f"  camera_name: {dataset['train']['camera_name'].shape}")
    
    # Process test split
    print("\nProcessing TEST split...")
    test_files = sorted(Path(test_dir).glob("sequence_*.pkl"))
    print(f"Found {len(test_files)} test sequences")
    
    for seq_file in test_files:
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        # Add to consolidated dataset
        dataset['test']['joints_2d'].append(data['data_input'])
        dataset['test']['joints_3d'].append(data['data_label'])
        dataset['test']['camera_name'].extend(data['camera_name'])
        dataset['test']['action'].extend(data['action'])
        dataset['test']['source'].extend(data['source'])
        dataset['test']['2.5d_factor'].append(data['2.5d_factor'])
        dataset['test']['joints_2.5d_image'].append(data['joints_2.5d_image'])
    
    # Convert lists to arrays
    dataset['test']['joints_2d'] = np.concatenate(dataset['test']['joints_2d'], axis=0)
    dataset['test']['joints_3d'] = np.concatenate(dataset['test']['joints_3d'], axis=0)
    dataset['test']['camera_name'] = np.array(dataset['test']['camera_name'])
    dataset['test']['action'] = np.array(dataset['test']['action'])
    dataset['test']['source'] = np.array(dataset['test']['source'])
    dataset['test']['2.5d_factor'] = np.concatenate(dataset['test']['2.5d_factor'], axis=0)
    dataset['test']['joints_2.5d_image'] = np.concatenate(dataset['test']['joints_2.5d_image'], axis=0)
    
    print(f"✓ Test data consolidated:")
    print(f"  joints_2d: {dataset['test']['joints_2d'].shape}")
    print(f"  joints_3d: {dataset['test']['joints_3d'].shape}")
    print(f"  camera_name: {dataset['test']['camera_name'].shape}")
    
    # Save consolidated dataset
    print(f"\nSaving to: {output_file}")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'wb') as f:
        pickle.dump(dataset, f)
    
    print("✓ Consolidated dataset saved!")
    
    # Verify
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    with open(output_file, 'rb') as f:
        verify = pickle.load(f)
    
    print(f"\nDataset structure:")
    print(f"  Top-level keys: {list(verify.keys())}")
    print(f"\nTrain split keys: {list(verify['train'].keys())}")
    print(f"  camera_name shape: {verify['train']['camera_name'].shape}")
    print(f"  action shape: {verify['train']['action'].shape}")
    print(f"  joints_2d shape: {verify['train']['joints_2d'].shape}")
    print(f"\nTest split keys: {list(verify['test'].keys())}")
    print(f"  camera_name shape: {verify['test']['camera_name'].shape}")
    print(f"  action shape: {verify['test']['action'].shape}")
    print(f"  joints_2d shape: {verify['test']['joints_2d'].shape}")
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print(f"\nConsolidated dataset ready: {output_file}")
    print("\nThis file will be used by DataReader for evaluation.")
    print("\nNext step:")
    print("  python train.py --config configs/h36m/custom_config.yaml")


if __name__ == '__main__':
    # Paths
    train_dir = 'data/motion3d/CUSTOM-243/train/'
    test_dir = 'data/motion3d/CUSTOM-243/test/'
    output_file = 'data/motion3d/MB_ft_h36m_custom.pkl'
    
    print(f"\nInput directories:")
    print(f"  Train: {train_dir}")
    print(f"  Test: {test_dir}")
    print(f"\nOutput file:")
    print(f"  {output_file}")
    
    create_consolidated_dataset(train_dir, test_dir, output_file)
