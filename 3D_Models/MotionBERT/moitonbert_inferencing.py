import os
import numpy as np
import argparse
from tqdm import tqdm
import imageio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lib.utils.tools import *
from lib.utils.learning import *
from lib.utils.utils_data import flip_data
from lib.data.dataset_wild import WildDetDataset
from lib.utils.vismo import render_and_save
import cv2
import time

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="/content/drive/MyDrive/MotionBERT/MotionBERT HF/cfg.yaml", help="Path to the config file.")
    parser.add_argument('-e', '--evaluate', default='/content/drive/MyDrive/MotionBERT/MotionBERT HF/checkpoints/motionbert_finetuned/best_model.pth', type=str, metavar='FILENAME', help='checkpoint to evaluate (file name)')
    parser.add_argument('-j', '--json_path', type=str, help='alphapose detection result json path')
    parser.add_argument('-v', '--vid_path', type=str, help='video path')
    parser.add_argument('-o', '--out_path', type=str, help='output path')
    parser.add_argument('--pixel', action='store_true', help='align with pixle coordinates')
    parser.add_argument('--focus', type=int, default=None, help='target person id')
    parser.add_argument('--clip_len', type=int, default=243, help='clip length for network input')
    opts = parser.parse_args()
    return opts

def draw_2d_pose_yolo(frame, keypoints):

    # Calculate neck point (midpoint between shoulders)
    x_neck = (keypoints[5][0] + keypoints[6][0]) / 2
    y_neck = (keypoints[5][1] + keypoints[6][1]) / 2
    c_neck = min(keypoints[5][2], keypoints[6][2])
    
    # Calculate spine center (midpoint between hips)
    x_spine = (keypoints[11][0] + keypoints[12][0]) / 2
    y_spine = (keypoints[11][1] + keypoints[12][1]) / 2
    c_spine = min(keypoints[11][2], keypoints[12][2])
    
    # MotionBERT style skeleton with CENTER SPINE
    skeleton = [
        # CENTER SPINE (GREEN) - hips to neck to nose
        ('spine', x_spine, y_spine, c_spine, x_neck, y_neck, c_neck),  # spine to neck
        ('head', x_neck, y_neck, c_neck, keypoints[0][0], keypoints[0][1], keypoints[0][2]),  # neck to nose
        
        # Horizontal connections
        ('shoulders', keypoints[5], keypoints[6]),   # shoulders
        ('hips', keypoints[11], keypoints[12]),      # hips
        
        # Left arm (YELLOW)
        ('left_arm_1', keypoints[5], keypoints[7]),  # left shoulder-elbow
        ('left_arm_2', keypoints[7], keypoints[9]),  # left elbow-wrist
        
        # Right arm (CYAN)
        ('right_arm_1', keypoints[6], keypoints[8]), # right shoulder-elbow
        ('right_arm_2', keypoints[8], keypoints[10]), # right elbow-wrist
        
        # Left leg (RED)
        ('left_leg_1', keypoints[11], keypoints[13]), # left hip-knee
        ('left_leg_2', keypoints[13], keypoints[15]), # left knee-ankle
        
        # Right leg (BLUE)
        ('right_leg_1', keypoints[12], keypoints[14]), # right hip-knee
        ('right_leg_2', keypoints[14], keypoints[16])  # right knee-ankle
    ]
    
    # Colors matching your reference image
    colors = {
        'spine': (0, 255, 0),        # green (BGR)
        'head': (0, 255, 0),         # green (BGR)
        'shoulders': (0, 255, 0),    # green (BGR)
        'hips': (0, 255, 0),         # green (BGR)
        'left_arm': (0, 255, 255),   # yellow (BGR)
        'right_arm': (255, 255, 0),  # cyan (BGR)
        'left_leg': (0, 0, 255),     # red (BGR)
        'right_leg': (255, 0, 0)     # blue (BGR)
    }
    
    frame_vis = frame.copy()
    
    # Draw skeleton connections
    for item in skeleton:
        part_name = item[0]
        
        if part_name in ['spine', 'head']:
            # These are calculated center points
            x1, y1, c1, x2, y2, c2 = item[1], item[2], item[3], item[4], item[5], item[6]
        else:
            # These are direct keypoint pairs
            kp1, kp2 = item[1], item[2]
            x1, y1, c1 = kp1[0], kp1[1], kp1[2]
            x2, y2, c2 = kp2[0], kp2[1], kp2[2]
        
        # Only draw if both points are confident
        if c1 > 0.5 and c2 > 0.5:
            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))
            
            # Determine color
            if 'left_arm' in part_name:
                color = colors['left_arm']
            elif 'right_arm' in part_name:
                color = colors['right_arm']
            elif 'left_leg' in part_name:
                color = colors['left_leg']
            elif 'right_leg' in part_name:
                color = colors['right_leg']
            else:
                color = colors.get(part_name, (0, 255, 0))
            
            cv2.line(frame_vis, pt1, pt2, color, 3)
    
    # Draw keypoints - ONLY body keypoints (5-16) + nose (0)
    keypoints_to_draw = [0] + list(range(5, 17))  # nose + body keypoints
    for i in keypoints_to_draw:
        x, y, c = keypoints[i]
        if c > 0.5:
            pt = (int(x), int(y))
            cv2.circle(frame_vis, pt, 5, (255, 255, 255), -1)  # white outer
            cv2.circle(frame_vis, pt, 3, (0, 0, 0), -1)        # black center
    
    return frame_vis

def detect_2d_poses_yolo(video_path):
  
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8m-pose.pt')
        print(" YOLOv8-pose loaded for 2D visualization (17 keypoints - COCO format)")
    except ImportError:
        print(" Install ultralytics: pip install ultralytics")
        return None
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    all_keypoints = []
    
    print("Detecting 2D poses for visualization (17 keypoints only)...")
    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, verbose=False)
        
        if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
            # Get first person's keypoints - YOLO returns (17, 3) for COCO format
            kpts = results[0].keypoints.data[0].cpu().numpy()  # Shape: (17, 3)
            
            # Ensure we have exactly 17 keypoints
            if kpts.shape[0] == 17:
                all_keypoints.append(kpts)
            else:
                # Fallback: create dummy keypoints if shape is unexpected
                print(f"⚠️ Warning: Expected 17 keypoints, got {kpts.shape[0]}. Using zeros.")
                all_keypoints.append(np.zeros((17, 3)))
        else:
            # No detection - add dummy keypoints (17, 3)
            all_keypoints.append(np.zeros((17, 3)))
    
    cap.release()
    print(f" Detected 2D poses: {len(all_keypoints)} frames with 17 keypoints each")
    return all_keypoints

def combine_videos_side_by_side(video_2d_path, video_3d_path, output_path):
    """
    Combine two videos side by side with error handling
    """
    cap_2d = cv2.VideoCapture(video_2d_path)
    cap_3d = cv2.VideoCapture(video_3d_path)
    
    # Check if videos opened successfully
    if not cap_2d.isOpened():
        print(f" Error: Could not open 2D video at {video_2d_path}")
        return
    if not cap_3d.isOpened():
        print(f" Error: Could not open 3D video at {video_3d_path}")
        cap_2d.release()
        return
    
    # Get video properties
    fps = int(cap_2d.get(cv2.CAP_PROP_FPS))
    width_2d = int(cap_2d.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_2d = int(cap_2d.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width_3d = int(cap_3d.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_3d = int(cap_3d.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Validate dimensions
    if width_2d <= 0 or height_2d <= 0:
        print(f" Error: Invalid 2D video dimensions ({width_2d}x{height_2d})")
        cap_2d.release()
        cap_3d.release()
        return
    
    if width_3d <= 0 or height_3d <= 0:
        print(f" Error: Invalid 3D video dimensions ({width_3d}x{height_3d})")
        cap_2d.release()
        cap_3d.release()
        return
    
    # Wait a moment for file system to sync (Google Drive issue)
    print(" Waiting for video files to sync...")
    time.sleep(2)
    
    # Resize to same height
    target_height = height_2d
    scale_3d = target_height / height_3d
    new_width_3d = int(width_3d * scale_3d)
    
    # Output video
    out_width = width_2d + new_width_3d
    out_height = target_height
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))
    
    if not out.isOpened():
        print(f" Error: Could not create output video at {output_path}")
        cap_2d.release()
        cap_3d.release()
        return
    
    print(f"Combining videos side by side (2D: {width_2d}x{height_2d}, 3D: {width_3d}x{height_3d})...")
    frame_count = 0
    while True:
        ret1, frame_2d = cap_2d.read()
        ret2, frame_3d = cap_3d.read()
        
        if not ret1 or not ret2:
            break
        
        # Resize 3D frame to match height
        frame_3d_resized = cv2.resize(frame_3d, (new_width_3d, target_height))
        
        # Combine horizontally
        combined = np.hstack([frame_2d, frame_3d_resized])
        out.write(combined)
        frame_count += 1
    
    cap_2d.release()
    cap_3d.release()
    out.release()
    print(f" Combined video saved: {output_path} ({frame_count} frames)")

# ============================================================================
# MAIN SCRIPT
# ============================================================================
opts = parse_args()
args = get_config(opts.config)

model_backbone = load_backbone(args)
if torch.cuda.is_available():
    model_backbone = nn.DataParallel(model_backbone)
    model_backbone = model_backbone.cuda()

print('Loading checkpoint', opts.evaluate)
checkpoint = torch.load(opts.evaluate, map_location=lambda storage, loc: storage)
model_backbone.load_state_dict(checkpoint['model_pos'], strict=False)
model_pos = model_backbone
model_pos.eval()

testloader_params = {
    'batch_size': 1,
    'shuffle': False,
    'num_workers': 8,
    'pin_memory': True,
    'prefetch_factor': 4,
    'persistent_workers': True,
    'drop_last': False
}

vid = imageio.get_reader(opts.vid_path, 'ffmpeg')
fps_in = vid.get_meta_data()['fps']
vid_size = vid.get_meta_data()['size']
os.makedirs(opts.out_path, exist_ok=True)

if opts.pixel:
    wild_dataset = WildDetDataset(opts.json_path, clip_len=opts.clip_len, vid_size=vid_size, scale_range=None, focus=opts.focus)
else:
    wild_dataset = WildDetDataset(opts.json_path, clip_len=opts.clip_len, scale_range=[1,1], focus=opts.focus)

test_loader = DataLoader(wild_dataset, **testloader_params)

# ============================================================================
# STEP 1: Generate 3D poses (UNCHANGED - Original MotionBERT inference)
# ============================================================================
print("\n" + "="*80)
print("STEP 1: Generating 3D poses (original pipeline)")
print("="*80)

results_all = []
with torch.no_grad():
    for batch_input in tqdm(test_loader):
        N, T = batch_input.shape[:2]
        if torch.cuda.is_available():
            batch_input = batch_input.cuda()
        if args.no_conf:
            batch_input = batch_input[:, :, :, :2]
        if args.flip:    
            batch_input_flip = flip_data(batch_input)
            predicted_3d_pos_1 = model_pos(batch_input)
            predicted_3d_pos_flip = model_pos(batch_input_flip)
            predicted_3d_pos_2 = flip_data(predicted_3d_pos_flip)
            predicted_3d_pos = (predicted_3d_pos_1 + predicted_3d_pos_2) / 2.0
        else:
            predicted_3d_pos = model_pos(batch_input)
        if args.rootrel:
            predicted_3d_pos[:,:,0,:]=0
        else:
            predicted_3d_pos[:,0,0,2]=0
            pass
        if args.gt_2d:
            predicted_3d_pos[...,:2] = batch_input[...,:2]
        results_all.append(predicted_3d_pos.cpu().numpy())

results_all = np.hstack(results_all)
results_all = np.concatenate(results_all)

# ============================================================================
# STEP 2: Render 3D visualization (UNCHANGED - Original render_and_save)
# ============================================================================
print("\n" + "="*80)
print("STEP 2: Rendering 3D visualization")
print("="*80)

video_3d_path = '%s/X3D.mp4' % (opts.out_path)
render_and_save(results_all, video_3d_path, keep_imgs=False, fps=fps_in)
print(f" 3D video saved: {video_3d_path}")

# Wait for file to be written
time.sleep(2)

# ============================================================================
# STEP 3: Detect 2D poses with YOLO (for visualization ONLY)
# ============================================================================
print("\n" + "="*80)
print("STEP 3: Detecting 2D poses with YOLO (visualization only)")
print("="*80)

keypoints_2d = detect_2d_poses_yolo(opts.vid_path)

if keypoints_2d is None:
    print(" Skipping 2D visualization - YOLO not available")
    print(f" Final output: {video_3d_path}")
else:
    # ============================================================================
    # STEP 4: Create 2D visualization video
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 4: Creating 2D pose visualization")
    print("="*80)
    
    cap = cv2.VideoCapture(opts.vid_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    video_2d_path = '%s/X2D_yolo.mp4' % (opts.out_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_2d_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    print("Drawing 2D poses on original video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx < len(keypoints_2d):
            frame_vis = draw_2d_pose_yolo(frame, keypoints_2d[frame_idx])
        else:
            frame_vis = frame
        
        out.write(frame_vis)
        frame_idx += 1
    
    cap.release()
    out.release()
    print(f" 2D video saved: {video_2d_path}")
    
    # Wait for file to be written
    time.sleep(2)
    
    # ============================================================================
    # STEP 5: Combine side by side
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 5: Combining videos side by side")
    print("="*80)
    
    final_output_path = '%s/X2D_3D_combined.mp4' % (opts.out_path)
    combine_videos_side_by_side(video_2d_path, video_3d_path, final_output_path)
    
    print("\n" + "="*80)
    print(" ALL DONE!")
    print("="*80)
    print(f"2D visualization: {video_2d_path}")
    print(f"3D visualization: {video_3d_path}")
    print(f"Combined output:  {final_output_path}")
    print("="*80)

# Save 3D poses
if opts.pixel:
    results_all = results_all * (min(vid_size) / 2.0)
    results_all[:,:,:2] = results_all[:,:,:2] + np.array(vid_size) / 2.0
np.save('%s/X3D.npy' % (opts.out_path), results_all)
print(f" 3D poses saved: {opts.out_path}/X3D.npy")