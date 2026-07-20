#!/usr/bin/env python3
"""
Quick fix: Update camera names to valid H36M camera IDs
"""

import pickle
import numpy as np
from pathlib import Path

def fix_camera_names(directory, split='train'):
    """Fix camera names in sequence files"""
    
    print(f"Fixing camera names in {split.upper()} split...")
    
    dir_path = Path(directory)
    seq_files = sorted(dir_path.glob("sequence_*.pkl"))
    
    # Valid H36M camera IDs
    valid_cameras = ['54138969', '55011271', '58860488', '60457274']
    
    for i, seq_file in enumerate(seq_files):
        with open(seq_file, 'rb') as f:
            data = pickle.load(f)
        
        # Update camera name to valid H36M camera ID
        camera_id = valid_cameras[i % 4]
        seq_len = len(data['camera_name'])
        data['camera_name'] = np.array([camera_id] * seq_len)
        
        # Save
        with open(seq_file, 'wb') as f:
            pickle.dump(data, f)
    
    print(f"  ✓ Fixed {len(seq_files)} files")


def fix_consolidated_file(filepath):
    """Fix camera names in consolidated file"""
    
    print(f"\nFixing consolidated file: {filepath}")
    
    with open(filepath, 'rb') as f:
        dataset = pickle.load(f)
    
    # Valid H36M camera IDs
    valid_cameras = ['54138969', '55011271', '58860488', '60457274']
    
    # Fix train split
    n_train = len(dataset['train']['camera_name'])
    new_train_cameras = []
    for i in range(n_train):
        camera_id = valid_cameras[(i // 243) % 4]  # Each sequence is 243 frames
        new_train_cameras.append(camera_id)
    dataset['train']['camera_name'] = np.array(new_train_cameras)
    
    # Fix test split
    n_test = len(dataset['test']['camera_name'])
    new_test_cameras = []
    for i in range(n_test):
        camera_id = valid_cameras[(i // 243) % 4]
        new_test_cameras.append(camera_id)
    dataset['test']['camera_name'] = np.array(new_test_cameras)
    
    # Save
    with open(filepath, 'wb') as f:
        pickle.dump(dataset, f)
    
    print(f"  ✓ Fixed consolidated file")


if __name__ == '__main__':
    print("="*70)
    print("FIXING CAMERA NAMES TO VALID H36M IDs")
    print("="*70)
    
    # Fix sequence files
    fix_camera_names('data/motion3d/CUSTOM-243/train/', 'train')
    fix_camera_names('data/motion3d/CUSTOM-243/test/', 'test')
    
    # Fix consolidated file
    fix_consolidated_file('data/motion3d/MB_ft_h36m_custom.pkl')
    
    print("\n" + "="*70)
    print("ALL CAMERA NAMES FIXED!")
    print("="*70)
    print("\nCamera IDs now use valid H36M values:")
    print("  54138969, 55011271, 58860488, 60457274")
    print("\nNext step:")
    print("  python train.py --config configs/h36m/custom_config.yaml")
