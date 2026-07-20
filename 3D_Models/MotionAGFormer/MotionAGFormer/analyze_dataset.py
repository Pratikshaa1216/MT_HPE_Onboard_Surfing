#!/usr/bin/env python3
"""
Script to analyze your dataset and compare it with MotionAGFormer's expected format
"""

import numpy as np
import sys

def analyze_npz_file(filepath, file_type="Unknown"):
    """Analyze the structure of an npz file"""
    print(f"\n{'='*60}")
    print(f"Analyzing {file_type} file: {filepath}")
    print(f"{'='*60}\n")
    
    try:
        data = np.load(filepath, allow_pickle=True)
        print(f"Keys in file: {list(data.keys())}\n")
        
        for key in data.keys():
            item = data[key]
            print(f"Key: '{key}'")
            print(f"  Type: {type(item)}")
            
            if isinstance(item, np.ndarray):
                print(f"  Shape: {item.shape}")
                print(f"  Dtype: {item.dtype}")
                print(f"  Sample (first 2 elements): \n{item[:2] if len(item) > 0 else 'Empty'}\n")
                
                # If it's an object array (dictionary), try to inspect it
                if item.dtype == object:
                    try:
                        dict_data = item.item()
                        if isinstance(dict_data, dict):
                            print(f"  Dictionary keys: {list(dict_data.keys())}")
                            
                            # Show structure of nested data
                            for subject_key in list(dict_data.keys())[:2]:  # First 2 subjects
                                print(f"\n  Sample Subject: '{subject_key}'")
                                subject_data = dict_data[subject_key]
                                print(f"    Type: {type(subject_data)}")
                                
                                if isinstance(subject_data, dict):
                                    actions = list(subject_data.keys())[:2]  # First 2 actions
                                    print(f"    Sample Actions: {actions}")
                                    
                                    for action_key in actions:
                                        action_data = subject_data[action_key]
                                        print(f"\n    Action: '{action_key}'")
                                        print(f"      Type: {type(action_data)}")
                                        
                                        if isinstance(action_data, list):
                                            print(f"      Number of camera views: {len(action_data)}")
                                            for i, cam_data in enumerate(action_data[:2]):  # First 2 cameras
                                                if isinstance(cam_data, np.ndarray):
                                                    print(f"      Camera {i}: shape {cam_data.shape}")
                                        elif isinstance(action_data, np.ndarray):
                                            print(f"      Shape: {action_data.shape}")
                    except:
                        pass
            else:
                print(f"  Value: {item}\n")
                
    except Exception as e:
        print(f"Error loading file: {e}")

def show_expected_format():
    """Display the expected format for MotionAGFormer"""
    print("\n" + "="*60)
    print("EXPECTED FORMAT FOR MOTIONAGFORMER")
    print("="*60 + "\n")
    
    print("2D Pose Data (data_2d_h36m_*.npz):")
    print("-" * 40)
    print("""
Structure:
{
  'positions_2d': {
    'S1': {
      'Directions 1': [
        np.array(shape=(n_frames, 17, 2)),  # Camera 0
        np.array(shape=(n_frames, 17, 2)),  # Camera 1
        np.array(shape=(n_frames, 17, 2)),  # Camera 2
        np.array(shape=(n_frames, 17, 2))   # Camera 3
      ],
      'Discussion 1': [...],
      ...
    },
    'S5': {...},
    'S6': {...},
    'S7': {...},
    'S8': {...},
    'S9': {...},
    'S11': {...}
  }
}

Where:
- 17 joints: Standard Human3.6M skeleton
- 2 coordinates: (x, y) pixel coordinates
- 4 cameras: Human3.6M uses 4 camera views
""")
    
    print("\n3D Pose Data (data_3d_h36m.npz):")
    print("-" * 40)
    print("""
Structure:
{
  'positions_3d': {
    'S1': {
      'Directions 1': np.array(shape=(n_frames, 17, 3)),
      'Discussion 1': np.array(shape=(n_frames, 17, 3)),
      ...
    },
    'S5': {...},
    ...
  }
}

Where:
- 17 joints: Standard Human3.6M skeleton
- 3 coordinates: (x, y, z) in mm
""")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Analyze provided files
        for i, filepath in enumerate(sys.argv[1:], 1):
            file_type = "2D Data" if "2d" in filepath.lower() else "3D Data" if "3d" in filepath.lower() else "Unknown"
            analyze_npz_file(filepath, file_type)
    
    # Always show expected format
    show_expected_format()