#!/usr/bin/env python3
"""
Split single pickle file into individual sequence files for MotionAGFormer
"""

import pickle
import numpy as np
from pathlib import Path

def split_into_sequence_files(input_file, output_dir, split='train'):
    """
    Split single pickle file into individual sequence files
    
    Args:
        input_file: Path to the combined pickle file
        output_dir: Directory to save individual files
        split: 'train' or 'test'
    """
    
    print("="*70)
    print(f"SPLITTING {split.upper()} DATA INTO INDIVIDUAL FILES")
    print("="*70)
    
    # Load the combined file
    print(f"\nLoading: {input_file}")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    
    data_input = data['data_input']  # Shape: (N, T, J, C)
    data_label = data['data_label']  # Shape: (N, T, J, 3)
    
    n_sequences = data_input.shape[0]
    print(f"✓ Loaded {n_sequences} sequences")
    print(f"  Input shape: {data_input.shape}")
    print(f"  Label shape: {data_label.shape}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating individual files in: {output_path}")
    
    # Save each sequence as a separate file
    for i in range(n_sequences):
        # Get this sequence
        seq_input = data_input[i]  # Shape: (T, J, C)
        seq_label = data_label[i]  # Shape: (T, J, 3)
        
        # Create individual file
        seq_data = {
            'data_input': seq_input,
            'data_label': seq_label,
        }
        
        # Save with sequential naming
        output_file = output_path / f"sequence_{i:04d}.pkl"
        with open(output_file, 'wb') as f:
            pickle.dump(seq_data, f)
        
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Saved {i + 1}/{n_sequences} files...")
    
    print(f"✓ All {n_sequences} files saved!")
    
    # Verify a sample file
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    sample_file = output_path / "sequence_0000.pkl"
    with open(sample_file, 'rb') as f:
        verify = pickle.load(f)
    
    print(f"\nSample file: {sample_file}")
    print(f"  Keys: {list(verify.keys())}")
    print(f"  data_input shape: {verify['data_input'].shape}")
    print(f"  data_label shape: {verify['data_label'].shape}")
    
    print("\n" + "="*70)
    print("SUCCESS!")
    print("="*70)
    print(f"\nCreated {n_sequences} individual sequence files")
    print(f"Location: {output_path}/")
    print(f"Files: sequence_0000.pkl to sequence_{n_sequences-1:04d}.pkl")
    
    return n_sequences


if __name__ == '__main__':
    import sys
    
    # Paths for train and test splits
    train_input = 'data/motion3d/CUSTOM-243/train/MB_ft_h36m_custom.pkl'
    test_input = 'data/motion3d/CUSTOM-243/test/MB_ft_h36m_custom.pkl'
    
    train_output = 'data/motion3d/CUSTOM-243/train/'
    test_output = 'data/motion3d/CUSTOM-243/test/'
    
    print("\nProcessing TRAIN split...")
    n_train = split_into_sequence_files(train_input, train_output, 'train')
    
    print("\n" + "="*70)
    print("\nProcessing TEST split...")
    n_test = split_into_sequence_files(test_input, test_output, 'test')
    
    print("\n" + "="*70)
    print("COMPLETE SUMMARY")
    print("="*70)
    print(f"\nTrain sequences: {n_train} files in {train_output}")
    print(f"Test sequences: {n_test} files in {test_output}")
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("\n1. Remove the old combined pickle files:")
    print(f"   rm {train_input}")
    print(f"   rm {test_input}")
    print("\n2. Start training:")
    print("   python train.py --config configs/h36m/custom_config.yaml")