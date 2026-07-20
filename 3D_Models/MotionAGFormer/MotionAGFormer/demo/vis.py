import sys
import argparse
import cv2
from lib.preprocess import h36m_coco_format, revise_kpts
from lib.hrnet.gen_kpts import gen_video_kpts as hrnet_pose
import os 
import numpy as np
import torch
import torch.nn as nn
import glob
from tqdm import tqdm
import copy
import subprocess

sys.path.append(os.getcwd())
from demo.lib.utils import normalize_screen_coordinates, camera_to_world
from model.MotionAGFormer import MotionAGFormer

import matplotlib
import matplotlib.pyplot as plt 
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec

plt.switch_backend('agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

def show2Dpose(kps, img):
    connections = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5],
                   [5, 6], [0, 7], [7, 8], [8, 9], [9, 10],
                   [8, 11], [11, 12], [12, 13], [8, 14], [14, 15], [15, 16]]

    LR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)

    lcolor = (255, 0, 0)
    rcolor = (0, 0, 255)
    thickness = 3

    for j,c in enumerate(connections):
        start = map(int, kps[c[0]])
        end = map(int, kps[c[1]])
        start = list(start)
        end = list(end)
        cv2.line(img, (start[0], start[1]), (end[0], end[1]), lcolor if LR[j] else rcolor, thickness)
        cv2.circle(img, (start[0], start[1]), thickness=-1, color=(0, 255, 0), radius=3)
        cv2.circle(img, (end[0], end[1]), thickness=-1, color=(0, 255, 0), radius=3)

    return img


def show3Dpose(vals, ax):
    ax.view_init(elev=15., azim=70)

    lcolor=(0,0,1)
    rcolor=(1,0,0)

    I = np.array( [0, 0, 1, 4, 2, 5, 0, 7,  8,  8, 14, 15, 11, 12, 8,  9])
    J = np.array( [1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10])

    LR = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0,   1,  0,  0,  1,  1, 0, 0], dtype=bool)

    for i in np.arange( len(I) ):
        x, y, z = [np.array( [vals[I[i], j], vals[J[i], j]] ) for j in range(3)]
        ax.plot(x, y, z, lw=2, color = lcolor if LR[i] else rcolor)

    RADIUS = 0.72
    RADIUS_Z = 0.7

    xroot, yroot, zroot = vals[0,0], vals[0,1], vals[0,2]
    ax.set_xlim3d([-RADIUS+xroot, RADIUS+xroot])
    ax.set_ylim3d([-RADIUS+yroot, RADIUS+yroot])
    ax.set_zlim3d([-RADIUS_Z+zroot, RADIUS_Z+zroot])
    ax.set_aspect('auto') # works fine in matplotlib==2.2.2

    white = (1.0, 1.0, 1.0, 0.0)
    ax.xaxis.set_pane_color(white) 
    ax.yaxis.set_pane_color(white)
    ax.zaxis.set_pane_color(white)

    ax.tick_params('x', labelbottom = False)
    ax.tick_params('y', labelleft = False)
    ax.tick_params('z', labelleft = False)


def get_pose2D(video_path, output_dir, video_name):
    cap = cv2.VideoCapture(video_path)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    print('\nGenerating 2D pose...')
    keypoints, scores = hrnet_pose(video_path, det_dim=416, num_peroson=1, gen_output=True)
    keypoints, scores, valid_frames = h36m_coco_format(keypoints, scores)
    
    # Add conf score to the last dim
    keypoints = np.concatenate((keypoints, scores[..., None]), axis=-1)

    output_npz = output_dir + video_name + '_2D.npz'
    np.savez_compressed(output_npz, reconstruction=keypoints)


def img2video(video_path, output_dir, video_name):
    """
    Convert the combined pose images to a video
    """
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    cap.release()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    names = sorted(glob.glob(os.path.join(output_dir + 'pose/', '*.png')))
    
    if len(names) == 0:
        print(f"Warning: No images found in {output_dir}pose/ directory")
        return
    
    img = cv2.imread(names[0])
    if img is None:
        print(f"Warning: Could not read image {names[0]}")
        return
        
    size = (img.shape[1], img.shape[0])

    output_video_path = output_dir + video_name + '_output.mp4'
    videoWrite = cv2.VideoWriter(output_video_path, fourcc, fps, size) 

    print('\nGenerating output video...')
    for name in tqdm(names):
        img = cv2.imread(name)
        if img is not None:
            videoWrite.write(img)

    videoWrite.release()
    print(f'Output video saved at: {output_video_path}')


def showimage(ax, img):
    ax.set_xticks([])
    ax.set_yticks([]) 
    plt.axis('off')
    ax.imshow(img)


def pad_to_n_frames(keypoints, n_frames=243):
    """
    Pad keypoints to n_frames by repeating the last frame
    """
    current_frames = keypoints.shape[1]
    if current_frames >= n_frames:
        return keypoints[:, :n_frames, ...]
    
    # Pad by repeating last frame
    pad_frames = n_frames - current_frames
    last_frame = keypoints[:, -1:, ...]
    padding = np.repeat(last_frame, pad_frames, axis=1)
    return np.concatenate([keypoints, padding], axis=1)


def turn_into_clips_no_skip(keypoints, clip_size=243, overlap=121):
    """
    Split keypoints into overlapping clips without skipping frames.
    Uses sliding window approach to ensure all frames are processed.
    """
    clips = []
    n_frames = keypoints.shape[1]
    
    print(f'Total frames to process: {n_frames}')
    
    if n_frames <= clip_size:
        padded = pad_to_n_frames(keypoints, clip_size)
        clips.append(padded)
        frame_to_clip_map = {i: [(0, i)] for i in range(n_frames)}
        return clips, frame_to_clip_map
    
    # Create overlapping clips
    stride = clip_size - overlap
    frame_to_clip_map = {i: [] for i in range(n_frames)}
    
    for start_idx in range(0, n_frames, stride):
        end_idx = start_idx + clip_size
        
        if end_idx > n_frames:
            start_idx = n_frames - clip_size
            end_idx = n_frames
        
        clip = keypoints[:, start_idx:end_idx, ...]
        
        clip_idx = len(clips)
        for frame_idx in range(start_idx, end_idx):
            offset = frame_idx - start_idx
            frame_to_clip_map[frame_idx].append((clip_idx, offset))
        
        clips.append(clip)
        
        if end_idx >= n_frames:
            break
    
    print(f'Created {len(clips)} overlapping clips')
    return clips, frame_to_clip_map


def flip_data(data, left_joints=[1, 2, 3, 14, 15, 16], right_joints=[4, 5, 6, 11, 12, 13]):
    """
    data: [N, F, 17, D] or [F, 17, D]
    """
    flipped_data = copy.deepcopy(data)
    flipped_data[..., 0] *= -1  # flip x of all joints
    flipped_data[..., left_joints + right_joints, :] = flipped_data[..., right_joints + left_joints, :]
    return flipped_data


@torch.no_grad()
def get_pose3D(video_path, output_dir, video_name):
    args, _ = argparse.ArgumentParser().parse_known_args()
    args.n_layers, args.dim_in, args.dim_feat, args.dim_rep, args.dim_out = 16, 3, 128, 512, 3
    args.mlp_ratio, args.act_layer = 4, nn.GELU
    args.attn_drop, args.drop, args.drop_path = 0.0, 0.0, 0.0
    args.use_layer_scale, args.layer_scale_init_value, args.use_adaptive_fusion = True, 0.00001, True
    args.num_heads, args.qkv_bias, args.qkv_scale = 8, False, None
    args.hierarchical = False
    args.use_temporal_similarity, args.neighbour_num, args.temporal_connection_len = True, 2, 1
    args.use_tcn, args.graph_only = False, False
    args.n_frames = 243
    args = vars(args)

    # Reload model
    model = nn.DataParallel(MotionAGFormer(**args)).cuda()
    model_path = sorted(glob.glob(os.path.join('checkpoint/custom', 'best_epoch.pth.tr')))[0]
    pre_dict = torch.load(model_path, weights_only=False)
    model.load_state_dict(pre_dict['model'], strict=True)
    model.eval()

    # Load input keypoints
    keypoints = np.load(output_dir + video_name +'_2D.npz', allow_pickle=True)['reconstruction']
    clips, frame_to_clip_map = turn_into_clips_no_skip(keypoints)

    cap = cv2.VideoCapture(video_path)
    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    all_3d_outputs = {}

    print('\nGenerating 2D pose image...')
    for i in tqdm(range(video_length)):
        ret, img = cap.read()
        if img is None:
            continue
        img_size = img.shape

        input_2D = keypoints[0][i]
        image = show2Dpose(input_2D, copy.deepcopy(img))

        output_dir_2D = output_dir + 'pose2D/'
        os.makedirs(output_dir_2D, exist_ok=True)
        cv2.imwrite(output_dir_2D + str(('%04d' % i)) + '_2D.png', image)

    print('\nGenerating 3D pose...')
    
    clip_outputs = []
    for idx, clip in enumerate(tqdm(clips, desc="Processing clips")):
        input_2D = normalize_screen_coordinates(clip, w=img_size[1], h=img_size[0])
        input_2D_aug = flip_data(input_2D)

        input_2D = torch.from_numpy(input_2D.astype('float32')).cuda()
        input_2D_aug = torch.from_numpy(input_2D_aug.astype('float32')).cuda()

        output_3D_non_flip = model(input_2D)
        output_3D_flip = flip_data(model(input_2D_aug))
        output_3D = (output_3D_non_flip + output_3D_flip) / 2

        output_3D[:, :, 0, :] = 0
        clip_outputs.append(output_3D[0].cpu().detach().numpy())
    
    print('\nAveraging overlapping frames...')
    for frame_idx in tqdm(range(video_length), desc="Merging frames"):
        if frame_idx not in frame_to_clip_map:
            continue
        
        clip_indices = frame_to_clip_map[frame_idx]
        
        frame_predictions = []
        for clip_idx, offset in clip_indices:
            if clip_idx < len(clip_outputs):
                frame_predictions.append(clip_outputs[clip_idx][offset])
        
        if frame_predictions:
            avg_prediction = np.mean(frame_predictions, axis=0)
            all_3d_outputs[frame_idx] = avg_prediction

    output_dir_3D = output_dir + 'pose3D/'
    os.makedirs(output_dir_3D, exist_ok=True)
    
    output_3d_all = []
    
    print('\nGenerating 3D visualizations...')
    for frame_idx in tqdm(range(video_length), desc="Saving 3D poses"):
        if frame_idx not in all_3d_outputs:
            continue
        
        post_out = all_3d_outputs[frame_idx]
        
        rot = [0.1407056450843811, -0.1500701755285263, -0.755240797996521, 0.6223280429840088]
        rot = np.array(rot, dtype='float32')
        post_out = camera_to_world(post_out, R=rot, t=0)
        post_out[:, 2] -= np.min(post_out[:, 2])
        output_3d_all.append(post_out)

        fig = plt.figure(figsize=(9.6, 5.4))
        gs = gridspec.GridSpec(1, 1)
        gs.update(wspace=-0.00, hspace=0.05)
        ax = plt.subplot(gs[0], projection='3d')
        show3Dpose(post_out, ax)

        plt.savefig(output_dir_3D + str(('%04d' % frame_idx)) + '_3D.png', dpi=200, format='png', bbox_inches='tight')
        plt.close(fig)

    output_3d_all = np.stack(output_3d_all, axis=0)
    output_npz = os.path.join(output_dir, video_name +'_3D.npz')
    np.savez_compressed(output_npz, reconstruction=output_3d_all)

    print(f'3D keypoints saved successfully! Total frames: {len(output_3d_all)}')

    image_2d_dir = sorted(glob.glob(os.path.join(output_dir_2D, '*.png')))
    image_3d_dir = sorted(glob.glob(os.path.join(output_dir_3D, '*.png')))

    print(f'\nGenerating combined demo images...')
    
    output_dir_pose = output_dir + 'pose/'
    os.makedirs(output_dir_pose, exist_ok=True)
    
    num_combined = min(len(image_2d_dir), len(image_3d_dir))
    
    for i in tqdm(range(num_combined)):
        image_2d = plt.imread(image_2d_dir[i])
        image_3d = plt.imread(image_3d_dir[i])

        edge = (image_2d.shape[1] - image_2d.shape[0]) // 2
        image_2d = image_2d[:, edge:image_2d.shape[1] - edge]

        edge = 130
        image_3d = image_3d[edge:image_3d.shape[0] - edge, edge:image_3d.shape[1] - edge]

        font_size = 12
        fig = plt.figure(figsize=(15.0, 5.4))
        ax = plt.subplot(121)
        showimage(ax, image_2d)
        ax.set_title("Input", fontsize=font_size)

        ax = plt.subplot(122)
        showimage(ax, image_3d)
        ax.set_title("Reconstruction", fontsize=font_size)

        plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.margins(0, 0)
        plt.savefig(output_dir_pose + str(('%04d' % i)) + '_pose.png', dpi=200, bbox_inches='tight')
        plt.close(fig)


def main():
    video_folder = './demo/video/'
    
    allowed_ext = ('.mp4', '.mov', '.avi', '.mkv')
    video_files = [
        f for f in os.listdir(video_folder)
        if os.path.splitext(f)[1].lower() in allowed_ext
    ]
    
    if not video_files:
        print(f"No videos found in: {video_folder}")
        return

    for vid in video_files:
        video_path = os.path.join(video_folder, vid)
        video_name = os.path.splitext(vid)[0]

        output_dir = f'./demo/output/{video_name}/'
        os.makedirs(output_dir, exist_ok=True)

        print(f'\n{"="*60}')
        print(f'Processing: {vid}')
        print(f'{"="*60}')

        get_pose2D(video_path, output_dir, video_name)
        get_pose3D(video_path, output_dir, video_name)
        img2video(video_path, output_dir, video_name)
        
        print(f'\n{"="*60}')
        print(f'✅ Successfully processed: {vid}')
        print(f'Output directory: {output_dir}')
        print(f'{"="*60}\n')


if __name__ == '__main__':
    main()