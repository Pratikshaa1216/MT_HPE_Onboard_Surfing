#!/usr/bin/env python3
"""
Fix pickle file format for MotionAGFormer
Converts our format to the format MotionAGFormer expects
"""

import pickle
import numpy as np
from pathlib import Path

def fix_pickle_format(input_file, output_file=None):
    """
    Convert our pickle format to MotionAGFormer's expected format
    
    Our format:
    {
        'train': {
            'data_2d': array,
            'data_3d': array,
            'camera_params': list,
            'data_label': list
        },
        'test': {...}
    }
    
    MotionAGFormer expects:
    {
        'data_input': array,   # 2D poses
        'data_label': array,   # 3D poses
    }
    """
    
    print("="*70)
    print("FIXING PICKLE FILE FORMAT FOR MOTIONAGFORMER")
    print("="*70)
    
    # Load the existing file
    print(f"\nLoading: {input_file}")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✓ Loaded successfully")
    print(f"  Keys in file: {list(data.keys())}")
    
    # Process train split
    print("\nProcessing TRAIN split...")
    train_data = data['train']
    
    train_output = {
        'data_input': train_data['data_2d'],    # 2D poses
        'data_label': train_data['data_3d'],    # 3D poses (ground truth)
    }
    
    print(f"  data_input shape: {train_output['data_input'].shape}")
    print(f"  data_label shape: {train_output['data_label'].shape}")
    
    # Process test split
    print("\nProcessing TEST split...")
    test_data = data['test']
    
    test_output = {
        'data_input': test_data['data_2d'],     # 2D poses
        'data_label': test_data['data_3d'],     # 3D poses (ground truth)
    }
    
    print(f"  data_input shape: {test_output['data_input'].shape}")
    print(f"  data_label shape: {test_output['data_label'].shape}")
    
    # Determine output paths
    if output_file is None:
        # Save with _fixed suffix
        input_path = Path(input_file)
        output_train = input_path.parent / f"{input_path.stem}_train_fixed.pkl"
        output_test = input_path.parent / f"{input_path.stem}_test_fixed.pkl"
    else:
        output_train = Path(output_file).parent / "train" / Path(output_file).name
        output_test = Path(output_file).parent / "test" / Path(output_file).name
    
    # Save train split
    print(f"\nSaving TRAIN split to: {output_train}")
    output_train.parent.mkdir(parents=True, exist_ok=True)
    with open(output_train, 'wb') as f:
        pickle.dump(train_output, f)
    print("✓ Train split saved")
    
    # Save test split
    print(f"\nSaving TEST split to: {output_test}")
    output_test.parent.mkdir(parents=True, exist_ok=True)
    with open(output_test, 'wb') as f:
        pickle.dump(test_output, f)
    print("✓ Test split saved")
    
    # Verify
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    with open(output_train, 'rb') as f:
        verify_train = pickle.load(f)
    
    print(f"\nTrain file keys: {list(verify_train.keys())}")
    print(f"  ✓ 'data_input' exists: {verify_train['data_input'].shape}")
    print(f"  ✓ 'data_label' exists: {verify_train['data_label'].shape}")
    
    with open(output_test, 'rb') as f:
        verify_test = pickle.load(f)
    
    print(f"\nTest file keys: {list(verify_test.keys())}")
    print(f"  ✓ 'data_input' exists: {verify_test['data_input'].shape}")
    print(f"  ✓ 'data_label' exists: {verify_test['data_label'].shape}")
    
    print("\n" + "="*70)
    print("SUCCESS! FILES READY FOR MOTIONAGFORMER")
    print("="*70)
    
    print(f"\nTrain file: {output_train}")
    print(f"Test file: {output_test}")
    
    return output_train, output_test


if __name__ == '__main__':
    import sys
    
    # Default path
    input_file = 'data/motion3d/CUSTOM-243/train/MB_ft_h36m_custom.pkl'
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    
    print(f"Input file: {input_file}")
    
    # Fix the format
    train_file, test_file = fix_pickle_format(input_file)
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("\nYour files are now ready!")
    print("\nRun training with:")
    print("  python train.py --config configs/h36m/custom_config.yaml")