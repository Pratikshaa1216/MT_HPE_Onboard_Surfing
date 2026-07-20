#!/usr/bin/env python3
"""
Add required metadata to pickle files for H36M DataReader compatibility
"""

import pickle
import numpy as np
from pathlib import Path

def add_metadata_to_sequences(directory, split='train'):
    """
    Add required metadata to all sequence files in a directory
    
    Args:
        directory: Path to directory containing sequence files
        split: 'train' or 'test'
    """
    
    print("="*70)
    print(f"ADDING METADATA TO {split.upper()} FILES")
    print("="*70)
    
    dir_path = Path(directory)
    
    # Get all sequence files
    seq_files = sorted(dir_path.glob("sequence_*.pkl"))
    n_files = len(seq_files)
    
    print(f"\nFound {n_files} sequence files in {directory}")
    
    if n_files == 0:
        print("ERROR: No sequence files found!")
        return
    
    for i, seq_file in enumerate(seq_files):
        # Load existing data
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        # Get sequence length
        seq_len = data['data_input'].shape[0]  # Should be 243
        
        # Add required metadata
        data['camera_name'] = np.array(['cam_0'] * seq_len)  # Dummy camera name
        data['action'] = np.array([f'action_{i % 15}'] * seq_len)  # Dummy action
        data['source'] = np.array([f'S{(i % 4) + 1}_act_{i % 15:02d}_subact_01'] * seq_len)
        data['2.5d_factor'] = np.ones((seq_len, 1, 1))  # Scale factor (1.0 = no scaling)
        data['joints_2.5d_image'] = data['data_label'].copy()  # Copy 3D ground truth
        
        # Save updated data
        with open(seq_file, 'wb') as f:
            pickle.dump(data, f)
        
        if (i + 1) % 50 == 0 or i == 0 or i == n_files - 1:
            print(f"  Updated {i + 1}/{n_files} files...")
    
    print(f"✓ All {n_files} files updated with metadata!")
    
    # Verify
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    with open(seq_files[0], 'rb') as f:
        verify = pickle.load(f)
    
    print(f"\nSample file: {seq_files[0].name}")
    print(f"Keys: {list(verify.keys())}")
    print(f"\nMetadata added:")
    print(f"  camera_name: {verify['camera_name'].shape}")
    print(f"  action: {verify['action'].shape}")
    print(f"  source: {verify['source'].shape}")
    print(f"  2.5d_factor: {verify['2.5d_factor'].shape}")
    print(f"  joints_2.5d_image: {verify['joints_2.5d_image'].shape}")
    
    print("\nMetadata successfully added!")


if __name__ == '__main__':
    # Process train split
    print("\nProcessing TRAIN split...")
    train_dir = 'data/motion3d/CUSTOM-243/train/'
    add_metadata_to_sequences(train_dir, 'train')
    
    print("\n" + "="*70)
    
    # Process test split
    print("\nProcessing TEST split...")
    test_dir = 'data/motion3d/CUSTOM-243/test/'
    add_metadata_to_sequences(test_dir, 'test')
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)
    print("\nAll sequence files now have required metadata.")
    print("\nNext step:")
    print("  python train.py --config configs/h36m/custom_config.yaml")
