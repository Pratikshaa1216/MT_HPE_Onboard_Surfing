import torch
import numpy as np
import math
import cv2
from PIL import Image
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
import os
import shutil

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# -----------------------------
# Configuration
# -----------------------------
# Example:
# INPUT_VIDEOS_DIR = "/home/user/my_videos"
# BASE_OUTPUT_DIR = "/home/user/output"
# Input and output directories
INPUT_VIDEOS_DIR = "Data/raw_data/Videos"
BASE_OUTPUT_DIR = "Data/raw_data/2d_Data"

# Create organized directory structure
def create_project_structure():
    """Create organized folder structure for the pose estimation project"""
    dirs_to_create = [
        os.path.join(BASE_OUTPUT_DIR, "Output_videos"),
        os.path.join(BASE_OUTPUT_DIR, "Pose_data_npz_par1")
    ]

    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")

    return {
        'output_videos': os.path.join(BASE_OUTPUT_DIR, "Output_videos"),
        'pose_data_npz': os.path.join(BASE_OUTPUT_DIR, "Pose_data_npz_par1")
    }

# -----------------------------
# Load Models (once at the beginning)
# -----------------------------
# Models will be downloaded automatically on first run (~1-2GB)
print("Loading models...")
person_image_processor = AutoProcessor.from_pretrained("PekingU/rtdetr_r50vd_coco_o365")
person_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_coco_o365").to(device)

pose_processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-base")
pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-base").to(device)
print("Models loaded successfully!")

# -----------------------------
# Drawing utilities
# -----------------------------
def draw_points(image, keypoints, scores, pose_keypoint_color, keypoint_score_threshold, radius, show_keypoint_weight):
    if pose_keypoint_color is not None:
        assert len(pose_keypoint_color) == len(keypoints)
    for kid, (kpt, kpt_score) in enumerate(zip(keypoints, scores)):
        x_coord, y_coord = int(kpt[0]), int(kpt[1])
        if kpt_score > keypoint_score_threshold:
            color = tuple(int(c) for c in pose_keypoint_color[kid])
            if show_keypoint_weight:
                cv2.circle(image, (int(x_coord), int(y_coord)), radius, color, -1)
                transparency = max(0, min(1, kpt_score))
                cv2.addWeighted(image, transparency, image, 1 - transparency, 0, dst=image)
            else:
                cv2.circle(image, (int(x_coord), int(y_coord)), radius, color, -1)

def draw_links(image, keypoints, scores, keypoint_edges, link_colors, keypoint_score_threshold, thickness, show_keypoint_weight, stick_width=2):
    height, width, _ = image.shape
    if keypoint_edges is not None and link_colors is not None:
        assert len(link_colors) == len(keypoint_edges)
        for sk_id, sk in enumerate(keypoint_edges):
            x1, y1, score1 = (int(keypoints[sk[0], 0]), int(keypoints[sk[0], 1]), scores[sk[0]])
            x2, y2, score2 = (int(keypoints[sk[1], 0]), int(keypoints[sk[1], 1]), scores[sk[1]])
            if (
                x1 > 0 and x1 < width and y1 > 0 and y1 < height
                and x2 > 0 and x2 < width and y2 > 0 and y2 < height
                and score1 > keypoint_score_threshold and score2 > keypoint_score_threshold
            ):
                color = tuple(int(c) for c in link_colors[sk_id])
                if show_keypoint_weight:
                    X = (x1, x2)
                    Y = (y1, y2)
                    mean_x = np.mean(X)
                    mean_y = np.mean(Y)
                    length = ((Y[0] - Y[1]) ** 2 + (X[0] - X[1]) ** 2) ** 0.5
                    angle = math.degrees(math.atan2(Y[0] - Y[1], X[0] - X[1]))
                    polygon = cv2.ellipse2Poly(
                        (int(mean_x), int(mean_y)), (int(length / 2), int(stick_width)), int(angle), 0, 360, 1
                    )
                    cv2.fillConvexPoly(image, polygon, color)
                else:
                    cv2.line(image, (x1, y1), (x2, y2), color, thickness=thickness)

# -----------------------------
# Palette and edges
# -----------------------------
keypoint_edges = pose_model.config.edges

palette = np.array(
    [
        [255, 128, 0],
        [255, 153, 51],
        [255, 178, 102],
        [230, 230, 0],
        [255, 153, 255],
        [153, 204, 255],
        [255, 102, 255],
        [255, 51, 255],
        [102, 178, 255],
        [51, 153, 255],
        [255, 153, 153],
        [255, 102, 102],
        [255, 51, 51],
        [153, 255, 153],
        [102, 255, 102],
        [51, 255, 51],
        [0, 255, 0],
        [0, 0, 255],
        [255, 0, 0],
        [255, 255, 255],
    ]
)

link_colors = palette[[0, 0, 0, 0, 7, 7, 7, 9, 9, 9, 9, 9, 16, 16, 16, 16, 16, 16, 16]]
keypoint_colors = palette[[16, 16, 16, 16, 16, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0]]

# -----------------------------
# Video Processing Function
# -----------------------------
def process_video(video_path, output_paths):
    """Process a single video and save results"""
    print(f"Processing video: {os.path.basename(video_path)}")

    # Initialize pose data storage for this video
    all_keypoints = {}  # Dictionary to store keypoints per frame
    all_bboxes = {}     # Dictionary to store bounding boxes per frame
    frame_names = []    # List to store frame names/indices

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return False

    print(f"Video opened: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Total frames: {total_frames}, FPS: {fps}")

    # Create output video path
    video_filename = os.path.splitext(os.path.basename(video_path))[0]
    output_video_path = os.path.join(output_paths['output_videos'], f"{video_filename}_output.mp4")
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps,
                          (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

    print("Processing frames...")
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Progress indicator
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"Processing frame {frame_count}/{total_frames}")

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]

        # Store frame name
        frame_name = f"frame_{frame_count:06d}"
        frame_names.append(frame_name)

        # Stage 1: Detect humans
        inputs = person_image_processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = person_model(**inputs)

        results = person_image_processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([(image.height, image.width)], device=device), threshold=0.3
        )[0]

        person_boxes = results["boxes"][results["labels"] == 0].cpu().numpy()

        frame_keypoints = []  # Store keypoints for this frame
        frame_bboxes = []     # Store bounding boxes for this frame

        if len(person_boxes) > 0:
            # Convert from [x1, y1, x2, y2] to [x, y, w, h]
            person_boxes_xywh = person_boxes.copy()
            person_boxes_xywh[:, 2] = person_boxes_xywh[:, 2] - person_boxes_xywh[:, 0]
            person_boxes_xywh[:, 3] = person_boxes_xywh[:, 3] - person_boxes_xywh[:, 1]

            # Stage 2: Pose estimation
            inputs_pose = pose_processor(image, boxes=[person_boxes_xywh], return_tensors="pt").to(device)
            dataset_index = torch.tensor([0], device=device)

            with torch.no_grad():
                outputs_pose = pose_model(**inputs_pose, dataset_index=dataset_index)

            pose_results = pose_processor.post_process_pose_estimation(outputs_pose, boxes=[person_boxes_xywh])[0]

            for i, pose_result in enumerate(pose_results):
                scores = np.array(pose_result["scores"])
                keypoints = np.array(pose_result["keypoints"])

                # Store keypoints data (normalized coordinates)
                keypoints_norm = keypoints.copy()
                keypoints_norm[:, 0] /= frame_width  # Normalize x coordinates
                keypoints_norm[:, 1] /= frame_height  # Normalize y coordinates

                # Store bounding box data (normalized coordinates)
                box = person_boxes[i]
                cx = (box[0] + box[2]) / 2 / frame_width  # Normalized center x
                cy = (box[1] + box[3]) / 2 / frame_height  # Normalized center y
                width = (box[2] - box[0]) / frame_width  # Normalized width
                height = (box[3] - box[1]) / frame_height  # Normalized height

                # Combine keypoints with confidence scores
                kp_with_conf = np.hstack([keypoints_norm, scores[:, np.newaxis]])
                frame_keypoints.append(kp_with_conf)
                frame_bboxes.append([cx, cy, width, height])

                # Draw visualization
                draw_points(frame, keypoints, scores, keypoint_colors, keypoint_score_threshold=0.3, radius=4, show_keypoint_weight=False)
                draw_links(frame, keypoints, scores, keypoint_edges, link_colors, keypoint_score_threshold=0.3, thickness=1, show_keypoint_weight=False)

        # Store frame data (even if empty)
        all_keypoints[frame_name] = np.array(frame_keypoints) if frame_keypoints else np.array([])
        all_bboxes[frame_name] = np.array(frame_bboxes) if frame_bboxes else np.array([])
        frame_count += 1

        out.write(frame)

    cap.release()
    out.release()

    print(f"Video processing completed! Processed {frame_count} frames.")

    # Save pose data to NPZ format
    print("Saving pose data...")
    output_npz_path = os.path.join(output_paths['pose_data_npz'], f"{video_filename}_pose_predictions.npz")

    np.savez_compressed(
        output_npz_path,
        image_names=frame_names,
        keypoints=all_keypoints,
        bboxes=all_bboxes
    )

    print(f"Video processing complete!")
    print(f"Output video: {output_video_path}")
    print(f"Pose data: {output_npz_path}")

    return True

# -----------------------------
# Main Function
# -----------------------------
def main():
    """Main function to process all videos in the input directory"""

    # Create output directory structure
    output_paths = create_project_structure()

    # Check if input directory exists
    if not os.path.exists(INPUT_VIDEOS_DIR):
        print(f"Error: Input directory does not exist: {INPUT_VIDEOS_DIR}")
        return

    # Supported video extensions
    supported_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}

    # Get list of video files
    video_files = []
    for root, dirs, files in os.walk(INPUT_VIDEOS_DIR):
        for file in files:
            if any(file.lower().endswith(ext) for ext in supported_extensions):
                video_files.append(os.path.join(root, file))

    if not video_files:
        print(f"No supported video files found in '{INPUT_VIDEOS_DIR}' directory.")
        print(f"Supported formats: {', '.join(supported_extensions)}")
        return

    print(f"Found {len(video_files)} video(s) to process:")
    for video_file in video_files:
        print(f"  {os.path.basename(video_file)}")
    print()

    # Process each video
    successful_processing = 0

    for video_path in video_files:
        try:
            success = process_video(video_path, output_paths)
            if success:
                successful_processing += 1
                print(f"Successfully processed: {os.path.basename(video_path)}")
            else:
                print(f"Failed to process: {os.path.basename(video_path)}")
        except Exception as e:
            print(f"Error processing {os.path.basename(video_path)}: {str(e)}")

        print("-" * 60)

    print(f"\nProcessing complete!")
    print(f"Successfully processed {successful_processing} out of {len(video_files)} videos")
    print(f"\nOutput locations:")
    print(f"  Processed videos: {output_paths['output_videos']}") # e.g., "/home/user/videos"
    print(f"  Pose data (NPZ): {output_paths['pose_data_npz']}") # e.g., "/home/user/output"

if __name__ == "__main__":
    main()