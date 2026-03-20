import os
import json
import numpy as np
from PIL import Image
import cv2
from rtmlib import Body, draw_skeleton
import shutil
from datetime import datetime

# Configuration
INPUT_DIR = 'Data/raw_data/Videos'  # Directory containing input videos
BASE_OUTPUT_DIR = "Data/raw_data/2d_Data"  # Base directory to save all results
device = 'cuda'  # 'cpu', 'cuda', or 'mps'
backend = 'onnxruntime'  # 'opencv', 'onnxruntime', 'openvino'

# Video processing settings
FRAME_SKIP = 1  # Process every N frames (1 = process all frames, 2 = every other frame)
MAX_FRAMES = None  # Maximum frames to process (None = process entire video)

# Create organized directory structure
def create_project_structure():
    """Create organized folder structure for the pose estimation project"""

    # Main project directories
    dirs_to_create = [
        BASE_OUTPUT_DIR,
        os.path.join(BASE_OUTPUT_DIR, "input_videos"),
        os.path.join(BASE_OUTPUT_DIR, "output_videos_par6_rtmo26"),
        os.path.join(BASE_OUTPUT_DIR, "pose_data_npz_par6_rtmo26")
    ]

    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)

    return {
        'input_videos': os.path.join(BASE_OUTPUT_DIR, "input_videos"),
        'output_videos': os.path.join(BASE_OUTPUT_DIR, "output_videos_par6_rtmo26"),
        'pose_data_npz': os.path.join(BASE_OUTPUT_DIR, "pose_data_npz_par6_rtmo26")
    }

# Create directory structure
output_paths = create_project_structure()

# Load RTMPose model using Body solution with Halpe 26 keypoints model (includes foot keypoints)
print("Loading pose estimation model...")
body_estimator = Body(
    det='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip',  # Valid YOLOX-m detector model URL
    det_input_size=(640, 640),
    pose='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip',
    pose_input_size=(192, 256),  # Corrected to (width, height) to match model expectations (H=256, W=192)
    backend=backend,
    device=device
)

# Define Halpe 26 keypoint labels (includes foot points)
keypoint_labels = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe",
    "right_small_toe", "left_heel", "right_heel"
]

# Define thresholds
point_threshold = 0.3
box_threshold = 0.3

def process_frame(frame):
    """Process a single frame and return pose estimation results"""

    # Run inference
    keypoints, scores = body_estimator(frame)

    # Extract bounding boxes and keypoints in the format similar to original JS code
    predicted_boxes = []
    predicted_points = []

    # rtmlib returns keypoints and scores for each detected person
    for person_idx in range(len(keypoints)):
        person_keypoints = keypoints[person_idx]  # Shape: [26, 2] - x, y coordinates
        person_scores = scores[person_idx]        # Shape: [26] - confidence scores

        # Create bounding box from keypoints (find min/max x,y of visible keypoints)
        visible_points = person_keypoints[person_scores > 0.1]  # Only use visible keypoints
        if len(visible_points) > 0:
            xmin = float(np.min(visible_points[:, 0]))
            ymin = float(np.min(visible_points[:, 1]))
            xmax = float(np.max(visible_points[:, 0]))
            ymax = float(np.max(visible_points[:, 1]))

            # Calculate average score as box score
            box_score = float(np.mean(person_scores[person_scores > 0.1]))

            predicted_boxes.append([xmin, ymin, xmax, ymax, box_score])

            # Convert keypoints to format [x, y, score]
            person_points = []
            for j in range(len(person_keypoints)):
                x, y = person_keypoints[j]
                score = person_scores[j]
                person_points.append([float(x), float(y), float(score)])

            predicted_points.append(person_points)

    return {
        'frame_shape': frame.shape,
        'predicted_boxes': predicted_boxes,
        'predicted_points': predicted_points,
        'raw_keypoints': keypoints,
        'raw_scores': scores
    }

def save_pose_data_npz(all_frame_results, filename_base, video_info):
    """Save all pose data in NPZ format following the structure of the second example"""

    if not all_frame_results:
        print("No frame results to save")
        return None

    # Prepare data in the format of the second example
    image_names = []
    keypoints_dict = {}
    bboxes_dict = {}

    for frame_result in all_frame_results:
        frame_number = frame_result['frame_number']
        frame_height, frame_width = frame_result['frame_shape'][:2]

        # Create a base name for this frame (similar to how images would be named)
        base_name = f"frame_{frame_number:06d}"
        image_names.append(base_name)

        # Process keypoints for this frame
        frame_keypoints = []
        frame_bboxes = []

        for person_idx, person_points in enumerate(frame_result['predicted_points']):
            # Convert keypoints to normalized coordinates (YOLO format)
            kp_array = np.array(person_points)  # Shape: [26, 3] - [x, y, score]

            # Normalize coordinates (0-1 range)
            kp_array[:, 0] /= frame_width  # Normalize x
            kp_array[:, 1] /= frame_height  # Normalize y

            frame_keypoints.append(kp_array)

            # Convert bounding boxes to YOLO format [cx, cy, width, height]
            if person_idx < len(frame_result['predicted_boxes']):
                box = frame_result['predicted_boxes'][person_idx]
                if len(box) >= 4:  # Ensure we have at least [xmin, ymin, xmax, ymax]
                    xmin, ymin, xmax, ymax = box[:4]
                    cx = (xmin + xmax) / 2 / frame_width  # Normalized center x
                    cy = (ymin + ymax) / 2 / frame_height  # Normalized center y
                    width = (xmax - xmin) / frame_width    # Normalized width
                    height = (ymax - ymin) / frame_height  # Normalized height

                    frame_bboxes.append([cx, cy, width, height])

        # Store in dictionaries
        keypoints_dict[base_name] = np.array(frame_keypoints) if frame_keypoints else np.array([])
        bboxes_dict[base_name] = np.array(frame_bboxes) if frame_bboxes else np.array([])

    # Save NPZ file with the same structure as the second example
    npz_path = os.path.join(output_paths['pose_data_npz'], f"{filename_base}_pose_predictions.npz")

    np.savez(
        npz_path,
        image_names=image_names,
        keypoints=keypoints_dict,
        bboxes=bboxes_dict
    )

    print(f"NPZ file saved: {npz_path}")
    print(f"Data structure: {len(image_names)} frames with pose data")

    return npz_path

def copy_input_videos(video_files):
    """Copy input videos to the organized structure"""
    copied_videos = []

    for video_file in video_files:
        src_path = os.path.join(INPUT_DIR, video_file)
        dst_path = os.path.join(output_paths['input_videos'], video_file)

        try:
            shutil.copy2(src_path, dst_path)
            copied_videos.append(video_file)
            print(f"Copied input video: {video_file}")
        except Exception as e:
            print(f"Error copying {video_file}: {str(e)}")

    return copied_videos

def process_video(video_path):
    """Process a video file and return pose estimation results for all frames"""
    print(f"Processing video: {os.path.basename(video_path)}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_info = {
        'width': width,
        'height': height,
        'fps': fps,
        'total_frames': total_frames,
        'duration_seconds': total_frames / fps
    }

    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames, {total_frames/fps:.2f}s")

    # Prepare output video writer
    filename_base = os.path.splitext(os.path.basename(video_path))[0]
    output_video_path = os.path.join(output_paths['output_videos'], f"{filename_base}_pose_estimation.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Store all frame results
    all_frame_results = []
    frame_number = 0
    processed_frames = 0

    print("Processing frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames if needed
        if frame_number % FRAME_SKIP != 0:
            frame_number += 1
            continue

        # Process frame
        try:
            frame_results = process_frame(frame)

            if frame_results is not None:
                # Add frame metadata
                frame_results['frame_number'] = frame_number
                frame_results['timestamp'] = frame_number / fps
                all_frame_results.append(frame_results)

                # Create visualization
                keypoints_array = np.array(frame_results['raw_keypoints'])
                scores_array = np.array(frame_results['raw_scores'])

                # Draw skeleton on frame
                frame_with_pose = draw_skeleton(frame.copy(), keypoints_array, scores_array, kpt_thr=0.3)

                # Write frame to output video
                out.write(frame_with_pose)

                processed_frames += 1

                # Print progress
                if frame_number % (fps * 5) == 0:  # Every 5 seconds
                    progress = (frame_number / total_frames) * 100
                    print(f"Progress: {progress:.1f}% - Frame {frame_number}/{total_frames}")

                # Check if we've reached max frames limit
                if MAX_FRAMES is not None and processed_frames >= MAX_FRAMES:
                    print(f"Reached maximum frames limit: {MAX_FRAMES}")
                    break

        except Exception as e:
            error_msg = f"Error processing frame {frame_number}: {str(e)}"
            print(error_msg)

        frame_number += 1

    # Close resources
    cap.release()
    out.release()

    # Save pose data in NPZ format
    print("Saving pose data to NPZ format...")
    npz_path = save_pose_data_npz(all_frame_results, filename_base, video_info)

    return {
        'output_video': output_video_path,
        'npz_file': npz_path,
        'processed_frames': processed_frames
    }

def main():
    """Main function to process all videos in input directory"""

    # Check if input directory exists
    if not os.path.exists(INPUT_DIR):
        print(f"Creating input directory: {INPUT_DIR}")
        os.makedirs(INPUT_DIR)
        print(f"Please place your videos in the '{INPUT_DIR}' directory and run again.")
        return

    # Supported video extensions
    supported_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}

    # Get list of video files
    video_files = []
    for file in os.listdir(INPUT_DIR):
        if any(file.lower().endswith(ext) for ext in supported_extensions):
            video_files.append(file)

    if not video_files:
        print(f"No supported video files found in '{INPUT_DIR}' directory.")
        print(f"Supported formats: {', '.join(supported_extensions)}")
        return

    print(f"Found {len(video_files)} video(s) to process:")
    for vid_file in video_files:
        print(f"  {vid_file}")
    print()

    print(f"Processing settings:")
    print(f"Device: {device}")
    print(f"Backend: {backend}")
    print(f"Frame skip: {FRAME_SKIP} (process every {FRAME_SKIP} frame(s))")
    print(f"Max frames: {MAX_FRAMES if MAX_FRAMES else 'unlimited'}")
    print()

    # Copy input videos to organized structure
    print("Organizing input videos...")
    copied_videos = copy_input_videos(video_files)

    # Process each video
    all_results = []

    for video_file in video_files:
        video_path = os.path.join(INPUT_DIR, video_file)
        filename_base = os.path.splitext(video_file)[0]

        try:
            print(f"\n{'='*70}")
            print(f"Processing: {video_file}")
            print(f"{'='*70}")

            # Process the video
            results = process_video(video_path)

            if results is not None:
                all_results.append(results)

                print(f"\nVideo processing complete!")
                print(f"Results saved:")
                print(f"Output video: {os.path.basename(results['output_video'])}")
                if results['npz_file'] is not None:
                    print(f"NPZ pose data: {os.path.basename(results['npz_file'])}")
                print(f"Processed {results['processed_frames']} frames")
                print()
            else:
                print(f"Failed to process {video_file}")

        except Exception as e:
            print(f"Error processing {video_file}: {str(e)}")
            continue

    print(f"\nAll videos processed successfully!")
    print(f"Check the '{BASE_OUTPUT_DIR}' directory for results")
    print(f"\nQuick Access:")
    print(f"  Output videos: {output_paths['output_videos']}")
    print(f"  NPZ pose data: {output_paths['pose_data_npz']}")

if __name__ == "__main__":
    main()