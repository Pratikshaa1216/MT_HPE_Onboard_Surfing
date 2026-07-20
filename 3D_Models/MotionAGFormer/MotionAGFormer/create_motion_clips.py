#!/usr/bin/env python3
"""
Modified Motion Clip Creator for Pre-Split Data
Handles separate train/valid/test files that are already in MotionAGFormer format
"""

import numpy as np
import argparse
from pathlib import Path
import pickle

class MotionClipCreatorPreSplit:
    """Creates motion clips from already-split train/valid/test data"""
    
    def __init__(self, n_frames=243, stride=81, data_root='data/motion3d'):
        """
        Args:
            n_frames: Number of frames per clip (27/81/243)
            stride: Sliding window stride
            data_root: Root directory containing the data
        """
        self.n_frames = n_frames
        self.stride = stride
        self.data_root = Path(data_root)
        
        print("="*70)
        print("MOTION CLIP CREATOR - Pre-Split Data")
        print("="*70)
        print(f"Clip length: {n_frames} frames")
        print(f"Stride: {stride} frames")
        print(f"Data directory: {data_root}")
        print()
    
    def load_split_data(self, file_2d, file_3d, split_name="train"):
        """
        Load already-converted data from a specific split
        
        Args:
            file_2d: Filename for 2D data (e.g., 'train_2d_h36m_custom.npz')
            file_3d: Filename for 3D data (e.g., 'train_3d_h36m.npz')
            split_name: Name of split for logging
        
        Returns:
            data_2d, data_3d dictionaries
        """
        path_2d = self.data_root / file_2d
        path_3d = self.data_root / file_3d
        
        print(f"[{split_name.upper()}] Loading data...")
        print(f"  2D: {path_2d}")
        print(f"  3D: {path_3d}")
        
        if not path_2d.exists():
            raise FileNotFoundError(f"2D file not found: {path_2d}")
        if not path_3d.exists():
            raise FileNotFoundError(f"3D file not found: {path_3d}")
        
        data_2d = np.load(path_2d, allow_pickle=True)['positions_2d'].item()
        data_3d = np.load(path_3d, allow_pickle=True)['positions_3d'].item()
        
        # Count total sequences
        n_subjects = len(data_2d)
        n_sequences = sum(len(data_2d[subj]) for subj in data_2d)
        
        print(f"  ✓ Loaded {n_subjects} subjects")
        print(f"  ✓ Total sequences: {n_sequences}")
        
        return data_2d, data_3d
    
    def create_clips_from_sequence(self, sequence, n_frames, stride):
        """
        Create overlapping clips from a single sequence
        
        Args:
            sequence: Array of shape (total_frames, n_joints, n_coords)
            n_frames: Number of frames per clip
            stride: Stride between clips
        
        Returns:
            List of clips
        """
        total_frames = sequence.shape[0]
        
        if total_frames < n_frames:
            # Sequence too short - pad with last frame
            print(f"    Warning: Sequence has {total_frames} frames, padding to {n_frames}")
            padding = np.repeat(sequence[-1:], n_frames - total_frames, axis=0)
            padded_sequence = np.concatenate([sequence, padding], axis=0)
            return [padded_sequence]
        
        clips = []
        start_idx = 0
        
        while start_idx + n_frames <= total_frames:
            clip = sequence[start_idx:start_idx + n_frames]
            clips.append(clip)
            start_idx += stride
        
        # Include last clip even if partial
        if start_idx < total_frames and total_frames - start_idx > n_frames // 2:
            clip = sequence[-n_frames:]
            clips.append(clip)
        
        return clips
    
    def process_split(self, data_2d, data_3d, split_name="train"):
        """
        Process all sequences in a split and create clips
        
        Args:
            data_2d: Dictionary of 2D poses
            data_3d: Dictionary of 3D poses
            split_name: Name of split for logging
        
        Returns:
            Dictionary with processed data
        """
        print(f"\n[{split_name.upper()}] Processing sequences...")
        
        split_data = {
            'data_2d': [],
            'data_3d': [],
            'camera_params': [],
            'data_label': []
        }
        
        total_clips = 0
        
        for subject in sorted(data_2d.keys()):
            print(f"\n  Subject: {subject}")
            
            for action in sorted(data_2d[subject].keys()):
                # Get 2D data (multi-view)
                views_2d = data_2d[subject][action]
                
                # Get 3D data (single)
                sequence_3d = data_3d[subject][action]
                
                # Process each camera view
                for cam_idx, view_2d in enumerate(views_2d):
                    # Ensure 2D and 3D have same number of frames
                    min_frames = min(view_2d.shape[0], sequence_3d.shape[0])
                    view_2d = view_2d[:min_frames]
                    sequence_3d_cam = sequence_3d[:min_frames]
                    
                    # Create clips
                    clips_2d = self.create_clips_from_sequence(
                        view_2d, self.n_frames, self.stride
                    )
                    
                    clips_3d = self.create_clips_from_sequence(
                        sequence_3d_cam, self.n_frames, self.stride
                    )
                    
                    n_clips = len(clips_2d)
                    total_clips += n_clips
                    
                    print(f"    {action} - Cam{cam_idx}: {n_clips} clips from {min_frames} frames")
                    
                    # Add to dataset
                    for clip_2d, clip_3d in zip(clips_2d, clips_3d):
                        split_data['data_2d'].append(clip_2d)
                        split_data['data_3d'].append(clip_3d)
                        
                        # Camera params (dummy if not available)
                        split_data['camera_params'].append({
                            'intrinsic': np.eye(3),
                            'extrinsic': np.eye(4)
                        })
                        
                        # Label for tracking
                        split_data['data_label'].append(
                            f"{subject}_{action}_cam{cam_idx}"
                        )
        
        # Convert lists to arrays
        split_data['data_2d'] = np.array(split_data['data_2d'])
        split_data['data_3d'] = np.array(split_data['data_3d'])
        
        print(f"\n  ✓ Total clips created: {total_clips}")
        print(f"  ✓ Final shape 2D: {split_data['data_2d'].shape}")
        print(f"  ✓ Final shape 3D: {split_data['data_3d'].shape}")
        
        return split_data
    
    def create_clips_from_splits(self, 
                                  train_2d_file='train_2d_h36m_custom.npz',
                                  train_3d_file='train_3d_h36m.npz',
                                  valid_2d_file='valid_2d_h36m_custom.npz',
                                  valid_3d_file='valid_3d_h36m.npz',
                                  use_valid=True):
        """
        Main function to create clips from pre-split data
        
        Args:
            train_2d_file: Training 2D data filename
            train_3d_file: Training 3D data filename
            valid_2d_file: Validation 2D data filename
            valid_3d_file: Validation 3D data filename
            use_valid: Whether to use validation data (True) or use train for both
        
        Returns:
            train_data, test_data (test_data will be validation if use_valid=True)
        """
        
        # Load training data
        print("\n" + "="*70)
        print("STEP 1: LOADING TRAINING DATA")
        print("="*70)
        train_2d, train_3d = self.load_split_data(
            train_2d_file, train_3d_file, "train"
        )
        
        # Process training data
        print("\n" + "="*70)
        print("STEP 2: CREATING TRAINING CLIPS")
        print("="*70)
        train_data = self.process_split(train_2d, train_3d, "train")
        
        # Handle validation/test data
        if use_valid:
            print("\n" + "="*70)
            print("STEP 3: LOADING VALIDATION DATA")
            print("="*70)
            valid_2d, valid_3d = self.load_split_data(
                valid_2d_file, valid_3d_file, "valid"
            )
            
            print("\n" + "="*70)
            print("STEP 4: CREATING VALIDATION CLIPS")
            print("="*70)
            test_data = self.process_split(valid_2d, valid_3d, "valid")
        else:
            print("\n" + "="*70)
            print("STEP 3: USING TRAINING DATA FOR VALIDATION")
            print("="*70)
            print("(Creating separate clips from training data for validation)")
            test_data = self.process_split(train_2d, train_3d, "valid")
        
        return train_data, test_data
    
    def save_preprocessed_data(self, train_data, test_data, 
                                output_file='MB_ft_h36m_custom.pkl'):
        """Save preprocessed motion clips"""
        
        output_path = self.data_root / output_file
        
        print("\n" + "="*70)
        print("SAVING PREPROCESSED DATA")
        print("="*70)
        print(f"Output file: {output_path}")
        
        # Combine into final structure
        final_data = {
            'train': train_data,
            'test': test_data,  # This is actually validation data
            'metadata': {
                'n_frames': self.n_frames,
                'stride': self.stride,
                'n_joints': 17,
                'n_dimensions_2d': 2,
                'n_dimensions_3d': 3,
                'note': 'test split contains validation data'
            }
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(final_data, f)
        
        print("✓ Data saved successfully!")
        
        # Summary
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"\nTraining clips: {train_data['data_2d'].shape[0]}")
        print(f"  Shape 2D: {train_data['data_2d'].shape}")
        print(f"  Shape 3D: {train_data['data_3d'].shape}")
        
        print(f"\nValidation clips: {test_data['data_2d'].shape[0]}")
        print(f"  Shape 2D: {test_data['data_2d'].shape}")
        print(f"  Shape 3D: {test_data['data_3d'].shape}")
        
        print(f"\nClip specifications:")
        print(f"  Frames per clip: {self.n_frames}")
        print(f"  Stride: {self.stride}")
        print(f"  Joints: 17")
        
        print(f"\nOutput saved to: {output_path}")
        
        return output_path
    
    def verify_preprocessed_data(self, filepath):
        """Verify the preprocessed data"""
        
        print("\n" + "="*70)
        print("VERIFICATION")
        print("="*70)
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        train = data['train']
        test = data['test']
        
        # Sanity checks
        print("\nRunning sanity checks...")
        
        assert train['data_2d'].shape[1] == self.n_frames, \
            f"Wrong number of frames! Expected {self.n_frames}, got {train['data_2d'].shape[1]}"
        assert train['data_2d'].shape[2] == 17, "Should have 17 joints!"
        assert train['data_2d'].shape[3] == 2, "Should have 2D coordinates!"
        assert train['data_3d'].shape[3] == 3, "Should have 3D coordinates!"
        
        print("✓ All checks passed!")
        
        print("\n" + "="*70)
        print("✅ MOTION CLIPS READY FOR TRAINING!")
        print("="*70)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Create motion clips from pre-split train/valid/test data'
    )
    
    parser.add_argument('--n-frames', type=int, default=243,
                        help='Number of frames per clip (27/81/243)')
    parser.add_argument('--stride', type=int, default=81,
                        help='Stride for sliding window')
    parser.add_argument('--data-root', type=str, default='data/motion3d',
                        help='Root directory for data')
    
    # Training data files
    parser.add_argument('--train-2d', type=str, default='train_2d_h36m_custom.npz',
                        help='Training 2D data filename')
    parser.add_argument('--train-3d', type=str, default='train_3d_h36m.npz',
                        help='Training 3D data filename')
    
    # Validation data files
    parser.add_argument('--valid-2d', type=str, default='valid_2d_h36m_custom.npz',
                        help='Validation 2D data filename')
    parser.add_argument('--valid-3d', type=str, default='valid_3d_h36m.npz',
                        help='Validation 3D data filename')
    
    # Options
    parser.add_argument('--use-valid', action='store_true', default=True,
                        help='Use validation data (default: True)')
    parser.add_argument('--no-valid', dest='use_valid', action='store_false',
                        help='Use training data for validation')
    
    parser.add_argument('--output', type=str, default='MB_ft_h36m_custom.pkl',
                        help='Output filename for preprocessed data')
    
    return parser.parse_args()


def main():
    """Main preprocessing pipeline"""
    
    args = parse_args()
    
    print("\n" + "="*70)
    print(" "*15 + "MOTION CLIP CREATOR")
    print(" "*10 + "Pre-Split Train/Valid/Test Data")
    print("="*70)
    
    print("\nConfiguration:")
    print(f"  Frames per clip: {args.n_frames}")
    print(f"  Stride: {args.stride}")
    print(f"  Data directory: {args.data_root}")
    print(f"\nInput files:")
    print(f"  Train 2D: {args.train_2d}")
    print(f"  Train 3D: {args.train_3d}")
    print(f"  Valid 2D: {args.valid_2d}")
    print(f"  Valid 3D: {args.valid_3d}")
    print(f"\nOptions:")
    print(f"  Use validation data: {args.use_valid}")
    print(f"  Output file: {args.output}")
    
    # Create clip creator
    creator = MotionClipCreatorPreSplit(
        n_frames=args.n_frames,
        stride=args.stride,
        data_root=args.data_root
    )
    
    try:
        # Create clips from splits
        train_data, test_data = creator.create_clips_from_splits(
            train_2d_file=args.train_2d,
            train_3d_file=args.train_3d,
            valid_2d_file=args.valid_2d,
            valid_3d_file=args.valid_3d,
            use_valid=args.use_valid
        )
        
        # Save preprocessed data
        output_path = creator.save_preprocessed_data(
            train_data, test_data, args.output
        )
        
        # Verify
        creator.verify_preprocessed_data(output_path)
        
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"\nYour data is ready for training!")
        print(f"Output file: {output_path}")
        print("\nNext steps:")
        print("1. Copy this file to MotionAGFormer/data/motion3d/")
        print("2. Update your config file:")
        print(f"   dt_file: '{args.output}'")
        print("3. Start training:")
        print("   python train.py --config configs/h36m/custom_config.yaml")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())