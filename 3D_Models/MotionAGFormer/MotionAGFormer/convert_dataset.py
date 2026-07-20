# #!/usr/bin/env python3
# """
# Convert dataset WITHOUT internal train/test splitting
# Use this AFTER you've already split your raw data
# """

# import numpy as np
# from pathlib import Path

# def convert_no_split(input_2d_path, input_3d_path,
#                     output_2d_path, output_3d_path,
#                     frames_per_sequence=1000):
#     """
#     Convert your flat array to MotionAGFormer format WITHOUT splitting
    
#     This assumes you've ALREADY split your data externally
#     """
    
#     print("="*70)
#     print("CONVERTING TO MOTIONAGFORMER FORMAT (NO SPLIT)")
#     print("="*70)
    
#     # Load data
#     print("\nLoading data...")
#     print(f"  2D: {input_2d_path}")
#     print(f"  3D: {input_3d_path}")
    
#     data_2d_raw = np.load(input_2d_path, allow_pickle=True)
#     data_3d_raw = np.load(input_3d_path, allow_pickle=True)
    
#     poses_2d = data_2d_raw['positions_2d']
#     poses_3d = data_3d_raw['positions_3d']
    
#     print(f"  ✓ 2D: {poses_2d.shape}")
#     print(f"  ✓ 3D: {poses_3d.shape}")
    
#     total_frames = poses_2d.shape[0]
    
#     # Organize into sequences (NO SPLITTING!)
#     print(f"\nOrganizing {total_frames} frames into sequences...")
    
#     n_sequences = (total_frames + frames_per_sequence - 1) // frames_per_sequence
    
#     sequences_2d = []
#     sequences_3d = []
    
#     for i in range(n_sequences):
#         start_idx = i * frames_per_sequence
#         end_idx = min((i + 1) * frames_per_sequence, total_frames)
        
#         sequences_2d.append(poses_2d[start_idx:end_idx])
#         sequences_3d.append(poses_3d[start_idx:end_idx])
    
#     print(f"  ✓ Created {len(sequences_2d)} sequences")
    
#     # Create MotionAGFormer structure (ALL as train subjects)
#     print("\nCreating MotionAGFormer structure...")
    
#     positions_2d = {}
#     positions_3d = {}
    
#     # Create subjects
#     n_subjects = max(1, n_sequences // 10)
    
#     for subj_idx in range(n_subjects):
#         subject = f'S{subj_idx + 1}'
#         positions_2d[subject] = {}
#         positions_3d[subject] = {}
        
#         # Assign sequences to this subject
#         start_seq = subj_idx * (n_sequences // n_subjects)
#         end_seq = (subj_idx + 1) * (n_sequences // n_subjects)
#         if subj_idx == n_subjects - 1:
#             end_seq = n_sequences
        
#         for seq_idx in range(start_seq, end_seq):
#             action_name = f'Action_{seq_idx - start_seq + 1}'
            
#             # 4 camera views
#             positions_2d[subject][action_name] = [
#                 sequences_2d[seq_idx],
#                 sequences_2d[seq_idx].copy(),
#                 sequences_2d[seq_idx].copy(),
#                 sequences_2d[seq_idx].copy()
#             ]
            
#             positions_3d[subject][action_name] = sequences_3d[seq_idx]
    
#     print(f"  ✓ Created {len(positions_2d)} subjects")
#     print(f"  Subjects: {list(positions_2d.keys())}")
    
#     # Save
#     print("\nSaving converted data...")
#     print(f"  2D: {output_2d_path}")
#     print(f"  3D: {output_3d_path}")
    
#     Path(output_2d_path).parent.mkdir(parents=True, exist_ok=True)
#     Path(output_3d_path).parent.mkdir(parents=True, exist_ok=True)
    
#     np.savez_compressed(output_2d_path, positions_2d=positions_2d)
#     np.savez_compressed(output_3d_path, positions_3d=positions_3d)
    
#     print("  ✓ Saved!")
    
#     # Verify
#     print("\nVerifying...")
#     verify_2d = np.load(output_2d_path, allow_pickle=True)['positions_2d'].item()
    
#     sample_subj = list(verify_2d.keys())[0]
#     sample_act = list(verify_2d[sample_subj].keys())[0]
    
#     print(f"  Sample: {sample_subj}, {sample_act}")
#     print(f"  Shape: {verify_2d[sample_subj][sample_act][0].shape}")
    
#     print("\n✅ Conversion complete!")
    
#     return output_2d_path, output_3d_path


# if __name__ == '__main__':
#     import argparse
    
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--input-2d', required=True)
#     parser.add_argument('--input-3d', required=True)
#     parser.add_argument('--output-2d', required=True)
#     parser.add_argument('--output-3d', required=True)
#     parser.add_argument('--frames-per-seq', type=int, default=1000)
    
#     args = parser.parse_args()
    
#     convert_no_split(
#         args.input_2d,
#         args.input_3d,
#         args.output_2d,
#         args.output_3d,
#         args.frames_per_seq
#     )












#!/usr/bin/env python3
"""
Convert dataset WITHOUT internal train/test splitting
Use this AFTER you've already split your raw data
"""

import numpy as np
from pathlib import Path

def convert_no_split(input_2d_path, input_3d_path,
                    output_2d_path, output_3d_path,
                    frames_per_sequence=1000):
    """
    Convert your flat array to MotionAGFormer format WITHOUT splitting
    
    This assumes you've ALREADY split your data externally
    """
    
    print("="*70)
    print("CONVERTING TO MOTIONAGFORMER FORMAT (NO SPLIT)")
    print("="*70)
    
    # Load data
    print("\nLoading data...")
    print(f"  2D: {input_2d_path}")
    print(f"  3D: {input_3d_path}")
    
    data_2d_raw = np.load(input_2d_path, allow_pickle=True)
    data_3d_raw = np.load(input_3d_path, allow_pickle=True)
    
    poses_2d = data_2d_raw['positions_2d']
    poses_3d = data_3d_raw['positions_3d']
    
    print(f"  ✓ 2D: {poses_2d.shape}")
    print(f"  ✓ 3D: {poses_3d.shape}")
    
    total_frames = poses_2d.shape[0]
    
    # Organize into sequences (NO SPLITTING!)
    print(f"\nOrganizing {total_frames} frames into sequences...")
    
    # Only create COMPLETE sequences (drop incomplete last sequence)
    n_sequences = total_frames // frames_per_sequence
    n_frames_used = n_sequences * frames_per_sequence
    n_frames_dropped = total_frames - n_frames_used
    
    sequences_2d = []
    sequences_3d = []
    
    for i in range(n_sequences):
        start_idx = i * frames_per_sequence
        end_idx = (i + 1) * frames_per_sequence
        
        sequences_2d.append(poses_2d[start_idx:end_idx])
        sequences_3d.append(poses_3d[start_idx:end_idx])
    
    print(f"  ✓ Created {len(sequences_2d)} complete sequences")
    if n_frames_dropped > 0:
        print(f"  ℹ Dropped {n_frames_dropped} frames (incomplete sequence)")
    
    # Create MotionAGFormer structure (ALL as train subjects)
    print("\nCreating MotionAGFormer structure...")
    
    positions_2d = {}
    positions_3d = {}
    
    # Create subjects
    n_subjects = max(1, n_sequences // 10)
    
    for subj_idx in range(n_subjects):
        subject = f'S{subj_idx + 1}'
        positions_2d[subject] = {}
        positions_3d[subject] = {}
        
        # Assign sequences to this subject
        start_seq = subj_idx * (n_sequences // n_subjects)
        end_seq = (subj_idx + 1) * (n_sequences // n_subjects)
        if subj_idx == n_subjects - 1:
            end_seq = n_sequences
        
        for seq_idx in range(start_seq, end_seq):
            action_name = f'Action_{seq_idx - start_seq + 1}'
            
            # 4 camera views
            positions_2d[subject][action_name] = [
                sequences_2d[seq_idx],
                sequences_2d[seq_idx].copy(),
                sequences_2d[seq_idx].copy(),
                sequences_2d[seq_idx].copy()
            ]
            
            positions_3d[subject][action_name] = sequences_3d[seq_idx]
    
    print(f"  ✓ Created {len(positions_2d)} subjects")
    print(f"  Subjects: {list(positions_2d.keys())}")
    
    # Save
    print("\nSaving converted data...")
    print(f"  2D: {output_2d_path}")
    print(f"  3D: {output_3d_path}")
    
    Path(output_2d_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_3d_path).parent.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(output_2d_path, positions_2d=positions_2d)
    np.savez_compressed(output_3d_path, positions_3d=positions_3d)
    
    print("  ✓ Saved!")
    
    # Verify
    print("\nVerifying...")
    verify_2d = np.load(output_2d_path, allow_pickle=True)['positions_2d'].item()
    
    sample_subj = list(verify_2d.keys())[0]
    sample_act = list(verify_2d[sample_subj].keys())[0]
    
    print(f"  Sample: {sample_subj}, {sample_act}")
    print(f"  Shape: {verify_2d[sample_subj][sample_act][0].shape}")
    
    print("\n✅ Conversion complete!")
    
    return output_2d_path, output_3d_path


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-2d', required=True)
    parser.add_argument('--input-3d', required=True)
    parser.add_argument('--output-2d', required=True)
    parser.add_argument('--output-3d', required=True)
    parser.add_argument('--frames-per-seq', type=int, default=1000)
    
    args = parser.parse_args()
    
    convert_no_split(
        args.input_2d,
        args.input_3d,
        args.output_2d,
        args.output_3d,
        args.frames_per_seq
    )



