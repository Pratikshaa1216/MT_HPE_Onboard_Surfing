# from __future__ import absolute_import
# from __future__ import division
# from __future__ import print_function

# import sys
# import os
# import os.path as osp
# import argparse
# import time
# import numpy as np
# from tqdm import tqdm
# import json
# import torch
# import torch.backends.cudnn as cudnn
# import cv2
# import copy

# from lib.hrnet.lib.utils.utilitys import plot_keypoint, PreProcess, write, load_json
# from lib.hrnet.lib.config import cfg, update_config
# from lib.hrnet.lib.utils.transforms import *
# from lib.hrnet.lib.utils.inference import get_final_preds
# from lib.hrnet.lib.models import pose_hrnet

# cfg_dir = 'demo/lib/hrnet/experiments/'
# model_dir = 'demo/lib/checkpoint/'

# # Loading human detector model
# from lib.yolov3.human_detector import load_model as yolo_model
# from lib.yolov3.human_detector import yolo_human_det as yolo_det
# from lib.sort.sort import Sort


# # def parse_args():
# #     parser = argparse.ArgumentParser(description='Train keypoints network')
# #     # general
# #     parser.add_argument('--cfg', type=str, default=cfg_dir + 'w48_384x288_adam_lr1e-3.yaml',
# #                         help='experiment configure file name')
# #     parser.add_argument('opts', nargs=argparse.REMAINDER, default=None,
# #                         help="Modify config options using the command-line")
# #     parser.add_argument('--modelDir', type=str, default=model_dir + 'pose_hrnet_w48_384x288.pth',
# #                         help='The model directory')
# #     parser.add_argument('--det-dim', type=int, default=416,
# #                         help='The input dimension of the detected image')
# #     parser.add_argument('--thred-score', type=float, default=0.30,
# #                         help='The threshold of object Confidence')
# #     parser.add_argument('-a', '--animation', action='store_true',
# #                         help='output animation')
# #     parser.add_argument('-np', '--num-person', type=int, default=1,
# #                         help='The maximum number of estimated poses')
# #     parser.add_argument("-v", "--video", type=str, default='camera',
# #                         help="input video file name")
# #     parser.add_argument('--gpu', type=str, default='0', help='input video')
# #     args = parser.parse_args()

# #     return args








# def parse_args():
#     parser = argparse.ArgumentParser(description='Train keypoints network')
    
#     # IMPORTANT: Make sure config file path is correct
#     cfg_file = os.path.join(cfg_dir, 'w48_384x288_adam_lr1e-3.yaml')
    
#     # Verify config file exists, if not create it
#     if not os.path.exists(cfg_file):
#         print(f"⚠️  Config file missing: {cfg_file}")
#         print("Creating config file...")
#         os.makedirs(cfg_dir, exist_ok=True)
        
#         config_content = """AUTO_RESUME: true
# CUDNN:
#   BENCHMARK: true
#   DETERMINISTIC: false
#   ENABLED: true
# OUTPUT_DIR: 'demo/lib/checkpoint/'

# MODEL:
#   NAME: pose_hrnet
#   NUM_JOINTS: 17
#   IMAGE_SIZE:
#     - 288
#     - 384
#   HEATMAP_SIZE:
#     - 72
#     - 96
#   SIGMA: 3
#   EXTRA:
#     PRETRAINED_LAYERS:
#       - 'conv1'
#       - 'bn1'
#       - 'conv2'
#       - 'bn2'
#       - 'layer1'
#       - 'transition1'
#       - 'stage2'
#       - 'transition2'
#       - 'stage3'
#       - 'transition3'
#       - 'stage4'
#     FINAL_CONV_KERNEL: 1
#     STAGE2:
#       NUM_MODULES: 1
#       NUM_BRANCHES: 2
#       BLOCK: BASIC
#       NUM_BLOCKS:
#         - 4
#         - 4
#       NUM_CHANNELS:
#         - 48
#         - 96
#       FUSE_METHOD: SUM
#     STAGE3:
#       NUM_MODULES: 4
#       NUM_BRANCHES: 3
#       BLOCK: BASIC
#       NUM_BLOCKS:
#         - 4
#         - 4
#         - 4
#       NUM_CHANNELS:
#         - 48
#         - 96
#         - 192
#       FUSE_METHOD: SUM
#     STAGE4:
#       NUM_MODULES: 3
#       NUM_BRANCHES: 4
#       BLOCK: BASIC
#       NUM_BLOCKS:
#         - 4
#         - 4
#         - 4
#         - 4
#       NUM_CHANNELS:
#         - 48
#         - 96
#         - 192
#         - 384
#       FUSE_METHOD: SUM
# """
#         with open(cfg_file, 'w') as f:
#             f.write(config_content)
#         print(f"✓ Config created: {cfg_file}\n")
    
#     # Parse arguments
#     parser.add_argument('--cfg', type=str, default=cfg_file,
#                         help='experiment configure file name')
#     parser.add_argument('opts', nargs=argparse.REMAINDER, default=[],  # ⭐ Changed to []
#                         help="Modify config options using the command-line")
#     parser.add_argument('--modelDir', type=str, 
#                         default=model_dir + 'pose_hrnet_w48_384x288.pth',
#                         help='The model directory')
#     parser.add_argument('--det-dim', type=int, default=416,
#                         help='The input dimension of the detected image')
#     parser.add_argument('--thred-score', type=float, default=0.30,
#                         help='The threshold of object Confidence')
#     parser.add_argument('-a', '--animation', action='store_true',
#                         help='output animation')
#     parser.add_argument('-np', '--num-person', type=int, default=1,
#                         help='The maximum number of estimated poses')
#     parser.add_argument("-v", "--video", type=str, default='camera',
#                         help="input video file name")
#     parser.add_argument('--gpu', type=str, default='0', help='input video')
    
#     # Parse with sys.argv trick to avoid conflicts
#     import sys
#     sys.argv = [sys.argv[0]]  # Reset argv to avoid parsing conflicts
#     args = parser.parse_args()
    
#     # Verify config loaded
#     if not os.path.exists(args.cfg):
#         raise FileNotFoundError(f"Config file not found: {args.cfg}")
    
#     return args




















# # def reset_config(args):
# #     update_config(cfg, args)

# #     # cudnn related setting
# #     cudnn.benchmark = cfg.CUDNN.BENCHMARK
# #     torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
# #     torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED












# def reset_config(args):
#     # Print what we're loading
#     print(f"Loading config from: {args.cfg}")
    
#     update_config(cfg, args)
    
#     # Verify STAGE2 is loaded
#     if 'STAGE2' not in cfg.MODEL.EXTRA:
#         print("\n❌ ERROR: Config loaded but STAGE2 missing!")
#         print(f"CONFIG.MODEL.EXTRA keys: {list(cfg.MODEL.EXTRA.keys())}")
        
#         # Try manual loading
#         print("Attempting manual config fix...")
#         import yaml
#         with open(args.cfg, 'r') as f:
#             yaml_cfg = yaml.safe_load(f)
        
#         if 'MODEL' in yaml_cfg and 'EXTRA' in yaml_cfg['MODEL']:
#             print(f"YAML has EXTRA: {yaml_cfg['MODEL']['EXTRA'].keys()}")
        
#         raise ValueError("Config file missing STAGE2. Check YAML syntax!")
#     else:
#         print("✓ Config loaded successfully with STAGE2")

#     # cudnn related setting
#     cudnn.benchmark = cfg.CUDNN.BENCHMARK
#     torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
#     torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED










# # # load model
# # def model_load(config):
# #     model = pose_hrnet.get_pose_net(config, is_train=False)
# #     if torch.cuda.is_available():
# #         model = model.cuda()

# #     state_dict = torch.load(config.OUTPUT_DIR)
# #     from collections import OrderedDict
# #     new_state_dict = OrderedDict()
# #     for k, v in state_dict.items():
# #         name = k  # remove module.
# #         #  print(name,'\t')
# #         new_state_dict[name] = v
# #     model.load_state_dict(new_state_dict)
# #     model.eval()
# #     # print('HRNet network successfully loaded')
    
# #     return model













# def model_load(config):
#     """Load pose model with HARDCODED config to avoid YAML merge issues"""
    
#     # Create a complete new config for the model
#     model_cfg = CN()
    
#     # Basic model settings
#     model_cfg.MODEL = CN()
#     model_cfg.MODEL.NAME = 'pose_hrnet'
#     model_cfg.MODEL.NUM_JOINTS = 17
#     model_cfg.MODEL.PRETRAINED = ''
#     model_cfg.MODEL.IMAGE_SIZE = [288, 384]
#     model_cfg.MODEL.HEATMAP_SIZE = [72, 96]
#     model_cfg.MODEL.SIGMA = 3
#     model_cfg.MODEL.TARGET_TYPE = 'gaussian'
#     model_cfg.MODEL.INIT_WEIGHTS = True
    
#     # Create EXTRA with all required stages
#     model_cfg.MODEL.EXTRA = CN(new_allowed=True)
#     model_cfg.MODEL.EXTRA.PRETRAINED_LAYERS = [
#         'conv1', 'bn1', 'conv2', 'bn2', 'layer1',
#         'transition1', 'stage2', 'transition2', 'stage3',
#         'transition3', 'stage4'
#     ]
#     model_cfg.MODEL.EXTRA.FINAL_CONV_KERNEL = 1
    
#     # STAGE2
#     model_cfg.MODEL.EXTRA.STAGE2 = CN()
#     model_cfg.MODEL.EXTRA.STAGE2.NUM_MODULES = 1
#     model_cfg.MODEL.EXTRA.STAGE2.NUM_BRANCHES = 2
#     model_cfg.MODEL.EXTRA.STAGE2.BLOCK = 'BASIC'
#     model_cfg.MODEL.EXTRA.STAGE2.NUM_BLOCKS = [4, 4]
#     model_cfg.MODEL.EXTRA.STAGE2.NUM_CHANNELS = [48, 96]
#     model_cfg.MODEL.EXTRA.STAGE2.FUSE_METHOD = 'SUM'
    
#     # STAGE3
#     model_cfg.MODEL.EXTRA.STAGE3 = CN()
#     model_cfg.MODEL.EXTRA.STAGE3.NUM_MODULES = 4
#     model_cfg.MODEL.EXTRA.STAGE3.NUM_BRANCHES = 3
#     model_cfg.MODEL.EXTRA.STAGE3.BLOCK = 'BASIC'
#     model_cfg.MODEL.EXTRA.STAGE3.NUM_BLOCKS = [4, 4, 4]
#     model_cfg.MODEL.EXTRA.STAGE3.NUM_CHANNELS = [48, 96, 192]
#     model_cfg.MODEL.EXTRA.STAGE3.FUSE_METHOD = 'SUM'
    
#     # STAGE4
#     model_cfg.MODEL.EXTRA.STAGE4 = CN()
#     model_cfg.MODEL.EXTRA.STAGE4.NUM_MODULES = 3
#     model_cfg.MODEL.EXTRA.STAGE4.NUM_BRANCHES = 4
#     model_cfg.MODEL.EXTRA.STAGE4.BLOCK = 'BASIC'
#     model_cfg.MODEL.EXTRA.STAGE4.NUM_BLOCKS = [4, 4, 4, 4]
#     model_cfg.MODEL.EXTRA.STAGE4.NUM_CHANNELS = [48, 96, 192, 384]
#     model_cfg.MODEL.EXTRA.STAGE4.FUSE_METHOD = 'SUM'
    
#     # Other required configs
#     model_cfg.OUTPUT_DIR = ''  # Not used
#     model_cfg.CUDNN = CN()
#     model_cfg.CUDNN.BENCHMARK = True
#     model_cfg.CUDNN.DETERMINISTIC = False
#     model_cfg.CUDNN.ENABLED = True
    
#     model_cfg.freeze()
    
#     # Create model
#     model = pose_hrnet.get_pose_net(model_cfg, is_train=False)
    
#     if torch.cuda.is_available():
#         model = model.cuda()

#     # ⭐ FIX: Get model path from global config or hardcode it
#     model_path = config.OUTPUT_DIR if config.OUTPUT_DIR else model_dir + 'pose_hrnet_w48_384x288.pth'
    
#     # Check if file exists
#     if not os.path.exists(model_path):
#         # Try alternative paths
#         alternative_paths = [
#             'demo/lib/checkpoint/pose_hrnet_w48_384x288.pth',
#             '/content/drive/MyDrive/MotionAGFormer/demo/lib/checkpoint/pose_hrnet_w48_384x288.pth',
#             model_dir + 'pose_hrnet_w48_384x288.pth'
#         ]
        
#         for alt_path in alternative_paths:
#             if os.path.exists(alt_path):
#                 model_path = alt_path
#                 break
#         else:
#             raise FileNotFoundError(
#                 f"HRNet model not found!\n"
#                 f"Tried: {model_path}\n"
#                 f"Please download from: https://drive.google.com/drive/folders/1_ENAMOsPM7FXmdYRbkwbFHgzQq_B_NQA\n"
#                 f"Save to: demo/lib/checkpoint/pose_hrnet_w48_384x288.pth"
#             )
    
#     print(f"Loading model weights from: {model_path}")
    
#     # Load weights
#     state_dict = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    
#     from collections import OrderedDict
#     new_state_dict = OrderedDict()
#     for k, v in state_dict.items():
#         name = k
#         new_state_dict[name] = v
    
#     model.load_state_dict(new_state_dict)
#     model.eval()
    
#     print('✓ HRNet model loaded successfully\n')
    
#     return model















# # def gen_video_kpts(video, det_dim=416, num_peroson=1, gen_output=False):
# #     # Updating configuration
# #     args = parse_args()
# #     reset_config(args)

# #     cap = cv2.VideoCapture(video)

# #     # Loading detector and pose model, initialize sort for track
# #     human_model = yolo_model(inp_dim=det_dim)
# #     pose_model = model_load(cfg)
# #     people_sort = Sort(min_hits=0)

# #     video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# #     kpts_result = []
# #     scores_result = []
# #     for ii in tqdm(range(video_length)):
# #         ret, frame = cap.read()

# #         if not ret:
# #             continue

# #         bboxs, scores = yolo_det(frame, human_model, reso=det_dim, confidence=args.thred_score)

# #         if bboxs is None or not bboxs.any():
# #             print('No person detected!')
# #             bboxs = bboxs_pre
# #             scores = scores_pre
# #         else:
# #             bboxs_pre = copy.deepcopy(bboxs) 
# #             scores_pre = copy.deepcopy(scores) 

# #         # Using Sort to track people
# #         people_track = people_sort.update(bboxs)

# #         # Track the first two people in the video and remove the ID
# #         if people_track.shape[0] == 1:
# #             people_track_ = people_track[-1, :-1].reshape(1, 4)
# #         elif people_track.shape[0] >= 2:
# #             people_track_ = people_track[-num_peroson:, :-1].reshape(num_peroson, 4)
# #             people_track_ = people_track_[::-1]
# #         else:
# #             continue

# #         track_bboxs = []
# #         for bbox in people_track_:
# #             bbox = [round(i, 2) for i in list(bbox)]
# #             track_bboxs.append(bbox)

# #         with torch.no_grad():
# #             # bbox is coordinate location
# #             inputs, origin_img, center, scale = PreProcess(frame, track_bboxs, cfg, num_peroson)

# #             inputs = inputs[:, [2, 1, 0]]

# #             if torch.cuda.is_available():
# #                 inputs = inputs.cuda()
# #             output = pose_model(inputs)

# #             # compute coordinate
# #             preds, maxvals = get_final_preds(cfg, output.clone().cpu().numpy(), np.asarray(center), np.asarray(scale))

# #         kpts = np.zeros((num_peroson, 17, 2), dtype=np.float32)
# #         scores = np.zeros((num_peroson, 17), dtype=np.float32)
# #         for i, kpt in enumerate(preds):
# #             kpts[i] = kpt

# #         for i, score in enumerate(maxvals):
# #             scores[i] = score.squeeze()

# #         kpts_result.append(kpts)
# #         scores_result.append(scores)

# #     # Convert to numpy arrays
# #     keypoints = np.array(kpts_result)
# #     scores = np.array(scores_result)












# def gen_video_kpts(video, det_dim=416, num_peroson=1, gen_output=False):
#     # ... existing code ...
    
#     cap = cv2.VideoCapture(video)
    
#     # === ADD THESE DEBUG CHECKS ===
#     if not cap.isOpened():
#         raise ValueError(f"Cannot open video file: {video}")
    
#     video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
#     print(f"\n=== VIDEO INFO ===")
#     print(f"Video path: {video}")
#     print(f"Total frames: {video_length}")
#     print(f"FPS: {fps}")
#     print(f"Resolution: {width}x{height}")
#     print("=" * 50)
    
#     if video_length == 0:
#         raise ValueError(f"Video has 0 frames! Check if file is valid.")
    
#     # Loading detector and pose model
#     print("\nLoading YOLO model...")
#     human_model = yolo_model(inp_dim=det_dim)
#     print("✓ YOLO loaded")
    
#     print("Loading HRNet model...")
#     pose_model = model_load(cfg)
#     print("✓ HRNet loaded")
    
#     people_sort = Sort(min_hits=0)

#     kpts_result = []
#     scores_result = []
    
#     bboxs_pre = None
#     scores_pre = None
    
#     frames_processed = 0
#     frames_with_detection = 0
    
#     for ii in tqdm(range(video_length)):
#         ret, frame = cap.read()

#         if not ret:
#             print(f"Warning: Cannot read frame {ii}")
#             continue
        
#         frames_processed += 1

#         bboxs, scores_det = yolo_det(frame, human_model, reso=det_dim, confidence=args.thred_score)
        
#         # === DEBUG: Print detection info ===
#         if ii == 0 or ii % 30 == 0:  # Print every 30 frames
#             print(f"\nFrame {ii}:")
#             print(f"  Detections: {bboxs.shape if bboxs is not None else 'None'}")
#             print(f"  Confidence threshold: {args.thred_score}")

#         if bboxs is None or not bboxs.any():
#             if ii < 5:  # Print for first 5 frames
#                 print(f'  ⚠️ No person detected in frame {ii}!')
            
#             if bboxs_pre is not None:
#                 bboxs = bboxs_pre
#                 scores_det = scores_pre
#             else:
#                 continue  # Skip this frame
#         else:
#             frames_with_detection += 1
#             bboxs_pre = copy.deepcopy(bboxs) 
#             scores_pre = copy.deepcopy(scores_det)

#         # ... rest of the code ...
        
#         kpts_result.append(kpts)
#         scores_result.append(scores_frame)
    
#     # === DEBUG: Print processing summary ===
#     print(f"\n=== PROCESSING SUMMARY ===")
#     print(f"Total video frames: {video_length}")
#     print(f"Frames read successfully: {frames_processed}")
#     print(f"Frames with person detected: {frames_with_detection}")
#     print(f"Frames added to results: {len(kpts_result)}")
#     print("=" * 50)
    
#     if len(kpts_result) == 0:
#         raise ValueError(
#             "No frames were processed successfully!\n"
#             "Possible reasons:\n"
#             "  1. No person detected in any frame (try lowering --thred-score)\n"
#             "  2. Video file is corrupted\n"
#             "  3. Detection models not loading properly"
#         )
    
#     keypoints = np.array(kpts_result)
#     scores = np.array(scores_result)
    
#     # ... rest of transpose code ...




#     # === DEBUG: Print shapes BEFORE processing ===
#     print(f"\n=== BEFORE TRANSPOSE ===")
#     print(f"keypoints.shape: {keypoints.shape}")
#     print(f"scores.shape: {scores.shape}")
#     print(f"keypoints.ndim: {keypoints.ndim}")
#     print(f"scores.ndim: {scores.ndim}")

#     # === FIX: Handle both 3D and 4D cases ===
#     if keypoints.ndim == 4:
#         # Normal case: multiple people or already has person dimension
#         # (T, M, N, 2) --> (M, T, N, 2)
#         print("Case: 4D keypoints detected")
#         keypoints = keypoints.transpose(1, 0, 2, 3)
#         scores = scores.transpose(1, 0, 2)
        
#     elif keypoints.ndim == 3:
#         # Single person case: person dimension missing
#         # (T, N, 2) --> (1, T, N, 2)
#         print("Case: 3D keypoints detected - adding person dimension")
        
#         # Add person dimension FIRST
#         keypoints = keypoints[:, np.newaxis, :, :]  # (T, N, 2) -> (T, 1, N, 2)
#         scores = scores[:, np.newaxis, :]            # (T, N) -> (T, 1, N)  ⭐ THIS WAS MISSING!
        
#         # Then transpose
#         keypoints = keypoints.transpose(1, 0, 2, 3)  # (T, 1, N, 2) -> (1, T, N, 2)
#         scores = scores.transpose(1, 0, 2)            # (T, 1, N) -> (1, T, N)
        
#     else:
#         raise ValueError(f"Unexpected keypoints shape: {keypoints.shape}. Expected 3D or 4D.")

#     # === DEBUG: Print shapes AFTER processing ===
#     print(f"\n=== AFTER TRANSPOSE ===")
#     print(f"keypoints.shape: {keypoints.shape}")
#     print(f"scores.shape: {scores.shape}")
#     print(f"Expected: keypoints=(M, T, N, 2), scores=(M, T, N)")
#     print("=" * 50 + "\n")

#     return keypoints, scores






from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import sys
import os
import os.path as osp
import argparse
import time
import numpy as np
from tqdm import tqdm
import json
import torch
import torch.backends.cudnn as cudnn
import cv2
import copy

from lib.hrnet.lib.utils.utilitys import plot_keypoint, PreProcess, write, load_json
from lib.hrnet.lib.config import cfg, update_config
from lib.hrnet.lib.utils.transforms import *
from lib.hrnet.lib.utils.inference import get_final_preds
from lib.hrnet.lib.models import pose_hrnet

cfg_dir = 'demo/lib/hrnet/experiments/'
model_dir = 'demo/lib/checkpoint/'

# Loading human detector model
from lib.yolov3.human_detector import load_model as yolo_model
from lib.yolov3.human_detector import yolo_human_det as yolo_det
from lib.sort.sort import Sort


def parse_args():
    parser = argparse.ArgumentParser(description='Train keypoints network')
    # general
    parser.add_argument('--cfg', type=str, default=cfg_dir + 'w48_384x288_adam_lr1e-3.yaml',
                        help='experiment configure file name')
    parser.add_argument('opts', nargs=argparse.REMAINDER, default=None,
                        help="Modify config options using the command-line")
    parser.add_argument('--modelDir', type=str, default=model_dir + 'pose_hrnet_w48_384x288.pth',
                        help='The model directory')
    parser.add_argument('--det-dim', type=int, default=416,
                        help='The input dimension of the detected image')
    parser.add_argument('--thred-score', type=float, default=0.30,
                        help='The threshold of object Confidence')
    parser.add_argument('-a', '--animation', action='store_true',
                        help='output animation')
    parser.add_argument('-np', '--num-person', type=int, default=1,
                        help='The maximum number of estimated poses')
    parser.add_argument("-v", "--video", type=str, default='camera',
                        help="input video file name")
    parser.add_argument('--gpu', type=str, default='0', help='input video')
    args = parser.parse_args()

    return args


def reset_config(args):
    update_config(cfg, args)

    # cudnn related setting
    cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED


# load model
def model_load(config):
    model = pose_hrnet.get_pose_net(config, is_train=False)
    if torch.cuda.is_available():
        model = model.cuda()

    state_dict = torch.load(config.OUTPUT_DIR)
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k  # remove module.
        #  print(name,'\t')
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.eval()
    # print('HRNet network successfully loaded')
    
    return model


def gen_video_kpts(video, det_dim=416, num_peroson=1, gen_output=False):
    # Updating configuration
    args = parse_args()
    reset_config(args)

    cap = cv2.VideoCapture(video)

    # Loading detector and pose model, initialize sort for track
    human_model = yolo_model(inp_dim=det_dim)
    pose_model = model_load(cfg)
    people_sort = Sort(min_hits=0)

    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    kpts_result = []
    scores_result = []
    for ii in tqdm(range(video_length)):
        ret, frame = cap.read()

        if not ret:
            continue

        bboxs, scores = yolo_det(frame, human_model, reso=det_dim, confidence=args.thred_score)

        if bboxs is None or not bboxs.any():
            print('No person detected!')
            bboxs = bboxs_pre
            scores = scores_pre
        else:
            bboxs_pre = copy.deepcopy(bboxs) 
            scores_pre = copy.deepcopy(scores) 

        # Using Sort to track people
        people_track = people_sort.update(bboxs)

        # Track the first two people in the video and remove the ID
        if people_track.shape[0] == 1:
            people_track_ = people_track[-1, :-1].reshape(1, 4)
        elif people_track.shape[0] >= 2:
            people_track_ = people_track[-num_peroson:, :-1].reshape(num_peroson, 4)
            people_track_ = people_track_[::-1]
        else:
            continue

        track_bboxs = []
        for bbox in people_track_:
            bbox = [round(i, 2) for i in list(bbox)]
            track_bboxs.append(bbox)

        with torch.no_grad():
            # bbox is coordinate location
            inputs, origin_img, center, scale = PreProcess(frame, track_bboxs, cfg, num_peroson)

            inputs = inputs[:, [2, 1, 0]]

            if torch.cuda.is_available():
                inputs = inputs.cuda()
            output = pose_model(inputs)

            # compute coordinate
            preds, maxvals = get_final_preds(cfg, output.clone().cpu().numpy(), np.asarray(center), np.asarray(scale))

        kpts = np.zeros((num_peroson, 17, 2), dtype=np.float32)
        scores = np.zeros((num_peroson, 17), dtype=np.float32)
        for i, kpt in enumerate(preds):
            kpts[i] = kpt

        for i, score in enumerate(maxvals):
            scores[i] = score.squeeze()

        kpts_result.append(kpts)
        scores_result.append(scores)

    keypoints = np.array(kpts_result)
    scores = np.array(scores_result)

    keypoints = keypoints.transpose(1, 0, 2, 3)  # (T, M, N, 2) --> (M, T, N, 2)
    scores = scores.transpose(1, 0, 2)  # (T, M, N) --> (M, T, N)

    return keypoints, scores