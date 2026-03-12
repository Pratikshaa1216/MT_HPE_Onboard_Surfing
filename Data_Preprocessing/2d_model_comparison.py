import numpy as np
import os
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from pathlib import Path
import glob

class PoseModelEvaluator:
    def __init__(self, model_folders, model_names, common_keypoint_mapping=None):
        """
        Initialize evaluator with multiple model folders
        
        Args:
            model_folders: List of paths to folders containing NPZ files for each model
            model_names: List of model names for identification
            common_keypoint_mapping: Dictionary mapping common indices to model-specific indices
        """
        self.model_folders = model_folders
        self.model_names = model_names
        self.common_keypoint_mapping = common_keypoint_mapping
        self.results = {}
        
        # Discovering and loading all NPZ files for each model
        self.model_data = {}
        self.npz_files = {}
        
        for name, folder_path in zip(model_names, model_folders):
            print(f"Loading {name} from folder: {folder_path}")
            
            # Finding all NPZ files in the folder
            npz_paths = glob.glob(os.path.join(folder_path, "*.npz"))
            if not npz_paths:
                print(f"Warning: No NPZ files found in {folder_path}")
                continue
                
            print(f"   Found {len(npz_paths)} NPZ files")
            self.npz_files[name] = npz_paths
            
            # Loading all NPZ files for this model
            model_all_data = {}
            for npz_path in npz_paths:
                try:
                    video_name = os.path.splitext(os.path.basename(npz_path))[0]
                    loaded_data = np.load(npz_path, allow_pickle=True)
                    
                    # Debugging: Print the structure of loaded data
                    print(f"   {video_name} keys: {list(loaded_data.keys())}")
                    
                    model_all_data[video_name] = loaded_data
                    print(f"   Loaded: {video_name}")
                except Exception as e:
                    print(f"   Failed to load {npz_path}: {str(e)}")
            
            self.model_data[name] = model_all_data
    
    def analyze_data_structure(self):
        """Analyze the structure of loaded NPZ files across all models"""
        print("\nData Structure Analysis:")
        print("=" * 50)
        
        for name, model_data in self.model_data.items():
            print(f"\n🔍 {name}:")
            total_frames = 0
            total_videos = len(model_data)
            
            for video_name, data in model_data.items():
                print(f"\n   {video_name}:")
                for key in data.keys():
                    if key == 'image_names':
                        frame_count = len(data[key])
                        total_frames += frame_count
                        print(f"      {key}: {frame_count} frames")
                        # Printing first few image names to understand structure
                        if frame_count > 0:
                            print(f"         Sample: {data[key][:3]}...")
                    
                    elif key == 'keypoints':
                        # Let's examine the structure of keypoints
                        keypoints_item = data[key]
                        print(f"      {key}: type={type(keypoints_item)}")
                        
                        # Checking if it's a dictionary or array
                        if isinstance(keypoints_item, np.ndarray) and keypoints_item.dtype == object:
                            # It's likely a dictionary stored as object array
                            keypoints_dict = keypoints_item.item()
                            if isinstance(keypoints_dict, dict):
                                print(f"         Structure: dictionary with {len(keypoints_dict)} entries")
                                if keypoints_dict:
                                    first_key = list(keypoints_dict.keys())[0]
                                    first_value = keypoints_dict[first_key]
                                    print(f"         Sample key: '{first_key}'")
                                    print(f"         Sample value shape: {first_value.shape}")
                    
                    elif key == 'bboxes':
                        bboxes_item = data[key]
                        print(f"      {key}: type={type(bboxes_item)}")
            
            print(f"   Total: {total_videos} videos, {total_frames} frames")
    
    def extract_common_keypoints(self, model_name, target_num_kpts=17):
        """
        Extract keypoints from all videos for a model in standardized format
        
        Args:
            model_name: Name of the model to extract keypoints from
            target_num_kpts: Number of keypoints to extract (17 for common evaluation)
        """
        model_data = self.model_data[model_name]
        all_videos_keypoints = []
        
        for video_name, data in model_data.items():
            print(f"   Processing {video_name}...")
            
            if 'image_names' not in data:
                print(f"      No image_names found in {video_name}")
                continue
                
            frame_names = data['image_names']
            video_keypoints = []
            
            # Handling keypoints structure - it might be stored as a dictionary in object array
            keypoints_data = data['keypoints']
            
            # Converting to dictionary if it's stored as object array
            if isinstance(keypoints_data, np.ndarray) and keypoints_data.dtype == object:
                keypoints_dict = keypoints_data.item()
            else:
                keypoints_dict = keypoints_data
            
            if not isinstance(keypoints_dict, dict):
                print(f"      Keypoints is not a dictionary: {type(keypoints_dict)}")
                continue
            
            for frame_name in frame_names:
                # Handling both string and integer indexing
                frame_kpts = None
                if frame_name in keypoints_dict:
                    frame_kpts = keypoints_dict[frame_name]
                elif isinstance(frame_name, str) and frame_name.isdigit():
                    # Trying integer index if frame_name is a numeric string
                    frame_kpts = keypoints_dict.get(int(frame_name))
                
                if frame_kpts is None:
                    # No detections in this frame
                    video_keypoints.append(np.array([]))
                    continue
                
                # Handling empty arrays
                if frame_kpts.size == 0:
                    video_keypoints.append(np.array([]))
                    continue
                    
                # Handling different keypoint formats
                processed_kpts = []
                for person_kpts in frame_kpts:
                    if person_kpts.size == 0:
                        continue
                        
                    # Reshaping to [num_keypoints, 3] if needed
                    if len(person_kpts.shape) == 1:
                        person_kpts = person_kpts.reshape(-1, 3)
                    
                    num_available_kpts = person_kpts.shape[0]
                    
                    if num_available_kpts == target_num_kpts:
                        # Already has the right number of keypoints
                        processed_kpts.append(person_kpts)
                    elif num_available_kpts > target_num_kpts:
                        # More keypoints available - take first target_num_kpts
                        processed_kpts.append(person_kpts[:target_num_kpts])
                    else:
                        # Fewering keypoints - pad with zeros
                        padded_kpts = np.zeros((target_num_kpts, 3))
                        padded_kpts[:num_available_kpts] = person_kpts
                        processed_kpts.append(padded_kpts)
                
                if processed_kpts:
                    video_keypoints.append(np.array(processed_kpts))
                else:
                    video_keypoints.append(np.array([]))
            
            all_videos_keypoints.extend(video_keypoints)
            print(f"      Processed {len(video_keypoints)} frames")
        
        return all_videos_keypoints

    def extract_common_keypoints_fixed(self, model_name, target_num_kpts=17):
        """
        Alternative method to extract keypoints - more robust handling
        """
        model_data = self.model_data[model_name]
        all_videos_keypoints = []
        
        for video_name, data in model_data.items():
            print(f"   Processing {video_name}...")
            
            if 'image_names' not in data:
                continue
                
            frame_names = data['image_names']
            video_keypoints = []
            
            # Getting keypoints data
            keypoints_data = data['keypoints']
            
            # Converting to dictionary if it's stored as object array
            if isinstance(keypoints_data, np.ndarray) and keypoints_data.dtype == object:
                keypoints_dict = keypoints_data.item()
            else:
                keypoints_dict = keypoints_data
            
            if not isinstance(keypoints_dict, dict):
                # Trying direct array access if dictionary conversion failed
                print(f"      Trying direct array access for keypoints...")
                for i, frame_name in enumerate(frame_names):
                    try:
                        # Trying to access by index
                        frame_kpts = keypoints_data[i] if i < len(keypoints_data) else np.array([])
                    except:
                        frame_kpts = np.array([])
                    
                    video_keypoints.append(self._process_single_frame_keypoints(frame_kpts, target_num_kpts))
            else:
                # Dictionary access
                for frame_name in frame_names:
                    frame_kpts = keypoints_dict.get(frame_name, np.array([]))
                    video_keypoints.append(self._process_single_frame_keypoints(frame_kpts, target_num_kpts))
            
            all_videos_keypoints.extend(video_keypoints)
            print(f"      Processed {len(video_keypoints)} frames")
        
        return all_videos_keypoints

    def _process_single_frame_keypoints(self, frame_kpts, target_num_kpts):
        """Process keypoints for a single frame"""
        if frame_kpts is None or frame_kpts.size == 0:
            return np.array([])
            
        processed_kpts = []
        
        # Ensuring we have a list of person keypoints
        if len(frame_kpts.shape) == 2:
            # Single person case - add batch dimension
            frame_kpts = [frame_kpts]
        
        for person_kpts in frame_kpts:
            if person_kpts.size == 0:
                continue
                
            # Reshaping to [num_keypoints, 3] if needed
            if len(person_kpts.shape) == 1:
                person_kpts = person_kpts.reshape(-1, 3)
            
            num_available_kpts = person_kpts.shape[0]
            
            if num_available_kpts == target_num_kpts:
                processed_kpts.append(person_kpts)
            elif num_available_kpts > target_num_kpts:
                processed_kpts.append(person_kpts[:target_num_kpts])
            else:
                padded_kpts = np.zeros((target_num_kpts, 3))
                padded_kpts[:num_available_kpts] = person_kpts
                processed_kpts.append(padded_kpts)
        
        return np.array(processed_kpts) if processed_kpts else np.array([])

    def calculate_temporal_metrics(self, keypoints_sequence, sigma=1.0):
        """
        Calculate temporal smoothness metrics
        """
        if not keypoints_sequence or all(arr.size == 0 for arr in keypoints_sequence):
            return {'jitter': np.inf, 'track_length': 0, 'stability': 0}
        
        # Filtering frames with detections
        valid_frames = [kpts for kpts in keypoints_sequence if kpts.size > 0]
        if len(valid_frames) < 3:
            return {'jitter': np.inf, 'track_length': len(valid_frames), 'stability': 0}
        
        # For simplicity, track first person across frames
        first_person_kpts = []
        for frame_kpts in valid_frames:
            if frame_kpts.size > 0 and len(frame_kpts) > 0:
                first_person_kpts.append(frame_kpts[0])  # Taking first person
        
        if len(first_person_kpts) < 3:
            return {'jitter': np.inf, 'track_length': len(first_person_kpts), 'stability': 0}
        
        try:
            # Converting to array: [num_frames, num_keypoints, 2] (x, y coordinates)
            kpts_array = np.array(first_person_kpts)[:, :, :2]
            
            # Calculating jitter (acceleration magnitude)
            velocity = np.diff(kpts_array, axis=0)
            acceleration = np.diff(velocity, axis=0)
            acceleration_magnitude = np.linalg.norm(acceleration, axis=-1)
            avg_jitter = np.mean(acceleration_magnitude)
            
            # Calculating smoothness after Gaussian filtering
            kpts_smoothed = gaussian_filter1d(kpts_array, sigma=sigma, axis=0)
            velocity_s = np.diff(kpts_smoothed, axis=0)
            acceleration_s = np.diff(velocity_s, axis=0)
            jitter_smoothed = np.mean(np.linalg.norm(acceleration_s, axis=-1))
            
            # Tracking stability
            total_frames = len(keypoints_sequence)
            detected_frames = len(valid_frames)
            stability = detected_frames / total_frames
            
            return {
                'jitter': avg_jitter,
                'jitter_smoothed': jitter_smoothed,
                'track_length': detected_frames,
                'stability': stability,
                'acceleration_std': np.std(acceleration_magnitude)
            }
        except Exception as e:
            print(f"      Error in temporal metrics: {e}")
            return {'jitter': np.inf, 'track_length': 0, 'stability': 0}

    def calculate_confidence_metrics(self, keypoints_sequence):
        """Calculate confidence-based metrics"""
        all_confidences = []
        
        for frame_kpts in keypoints_sequence:
            if frame_kpts.size > 0:
                for person_kpts in frame_kpts:
                    # Extracting confidence scores (third channel)
                    confidences = person_kpts[:, 2]
                    all_confidences.extend(confidences)
        
        if not all_confidences:
            return {'avg_confidence': 0, 'confidence_std': 0, 'high_confidence_ratio': 0}
        
        conf_array = np.array(all_confidences)
        high_confidence = np.sum(conf_array > 0.5) / len(conf_array)
        
        return {
            'avg_confidence': np.mean(conf_array),
            'confidence_std': np.std(conf_array),
            'high_confidence_ratio': high_confidence
        }

    def calculate_pose_quality_metrics(self, keypoints_sequence):
        """Calculate pose plausibility metrics"""
        all_bone_lengths = []
        all_symmetry_scores = []
        
        symmetry_pairs = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
        
        for frame_kpts in keypoints_sequence:
            if frame_kpts.size > 0:
                for person_kpts in frame_kpts:
                    if person_kpts.shape[0] >= 17:
                        kpts_2d = person_kpts[:, :2]
                        
                        bone_pairs = [
                            (5, 7), (7, 9), (6, 8), (8, 10),
                            (11, 13), (13, 15), (12, 14), (14, 16)
                        ]
                        
                        bone_lengths = []
                        for start, end in bone_pairs:
                            length = np.linalg.norm(kpts_2d[start] - kpts_2d[end])
                            bone_lengths.append(length)
                        
                        all_bone_lengths.extend(bone_lengths)
                        
                        symmetry_diffs = []
                        for left_idx, right_idx in symmetry_pairs:
                            if left_idx + 2 < 17 and right_idx + 2 < 17:
                                left_length = np.linalg.norm(kpts_2d[left_idx] - kpts_2d[left_idx + 2])
                                right_length = np.linalg.norm(kpts_2d[right_idx] - kpts_2d[right_idx + 2])
                                if left_length > 0 and right_length > 0:
                                    symmetry_ratio = min(left_length, right_length) / max(left_length, right_length)
                                    symmetry_diffs.append(symmetry_ratio)
                        
                        if symmetry_diffs:
                            all_symmetry_scores.extend(symmetry_diffs)
        
        if not all_bone_lengths:
            return {'bone_length_consistency': 0, 'symmetry_score': 0}
        
        bone_consistency = 1.0 - (np.std(all_bone_lengths) / np.mean(all_bone_lengths))
        avg_symmetry = np.mean(all_symmetry_scores) if all_symmetry_scores else 0
        
        return {
            'bone_length_consistency': max(0, bone_consistency),
            'symmetry_score': avg_symmetry
        }

    def evaluate_all_models(self):
        """Run comprehensive evaluation on all models"""
        print("\nStarting Comprehensive Model Evaluation")
        print("=" * 60)
        
        for model_name in self.model_names:
            if model_name not in self.model_data:
                print(f"Skipping {model_name} - no data loaded")
                continue
                
            print(f"\nEvaluating {model_name}...")
            
            # Using the fixed keypoint extraction method
            keypoints_sequence = self.extract_common_keypoints_fixed(model_name, target_num_kpts=17)
            
            if not keypoints_sequence:
                print(f"   No keypoints found for {model_name}")
                continue
            
            valid_frames = len([kpts for kpts in keypoints_sequence if kpts.size > 0])
            print(f"   Valid frames with detections: {valid_frames}/{len(keypoints_sequence)}")
            
            # Calculating all metrics
            temporal_metrics = self.calculate_temporal_metrics(keypoints_sequence)
            confidence_metrics = self.calculate_confidence_metrics(keypoints_sequence)
            quality_metrics = self.calculate_pose_quality_metrics(keypoints_sequence)
            
            # Combining all metrics
            model_results = {**temporal_metrics, **confidence_metrics, **quality_metrics}
            self.results[model_name] = model_results
            
            # Printing results
            print(f"   Temporal Metrics:")
            print(f"      Jitter: {model_results['jitter']:.6f}")
            print(f"      Stability: {model_results['stability']:.3f}")
            print(f"   Confidence Metrics:")
            print(f"      Avg Confidence: {model_results['avg_confidence']:.3f}")
            print(f"      High Confidence Ratio: {model_results['high_confidence_ratio']:.3f}")
            print(f"   Pose Quality:")
            print(f"      Bone Consistency: {model_results['bone_length_consistency']:.3f}")
            print(f"      Symmetry Score: {model_results['symmetry_score']:.3f}")

    def generate_comparison_report(self):
        """Generate a comprehensive comparison report"""
        if not self.results:
            print("No results available. Run evaluate_all_models() first.")
            return
        
        print("\n" + "=" * 70)
        print("COMPREHENSIVE MODEL COMPARISON REPORT")
        print("=" * 70)
        
        metrics = ['jitter', 'stability', 'avg_confidence', 'high_confidence_ratio', 
                  'bone_length_consistency', 'symmetry_score']
        metric_names = ['Jitter (Lower Better)', 'Stability (Higher Better)', 
                       'Avg Confidence (Higher Better)', 'High Confidence Ratio (Higher Better)',
                       'Bone Consistency (Higher Better)', 'Symmetry Score (Higher Better)']
        
        # Finding best model for each metric
        best_models = {}
        for metric, display_name in zip(metrics, metric_names):
            valid_models = [model for model in self.model_names if model in self.results]
            if not valid_models:
                continue
                
            if metric == 'jitter':
                best_value = min(self.results[model][metric] for model in valid_models)
                best_model = [model for model in valid_models if self.results[model][metric] == best_value][0]
            else:
                best_value = max(self.results[model][metric] for model in valid_models)
                best_model = [model for model in valid_models if self.results[model][metric] == best_value][0]
            
            best_models[metric] = (best_model, best_value)
        
        # Printing comparison table
        print(f"\n{'Metric':<25} {'Best Model':<20} {'Value':<15} {'All Models'}")
        print("-" * 80)
        
        for metric, display_name in zip(metrics, metric_names):
            if metric not in best_models:
                continue
                
            best_model, best_value = best_models[metric]
            all_values = []
            for model in self.model_names:
                if model in self.results:
                    all_values.append(self.results[model][metric])
                else:
                    all_values.append(np.nan)
            
            if metric == 'jitter':
                value_str = f"{best_value:.6f}"
                all_values_str = " | ".join(f"{val:.6f}" if not np.isnan(val) else "N/A" for val in all_values)
            else:
                value_str = f"{best_value:.3f}"
                all_values_str = " | ".join(f"{val:.3f}" if not np.isnan(val) else "N/A" for val in all_values)
            
            print(f"{display_name:<25} {best_model:<20} {value_str:<15} [{all_values_str}]")
        
        # Overall ranking
        print(f"\nOVERALL RANKING (Based on Multiple Metrics):")
        scores = {model: 0 for model in self.model_names if model in self.results}
        
        for metric in metrics:
            valid_models = [model for model in self.model_names if model in self.results]
            if not valid_models:
                continue
                
            if metric == 'jitter':
                sorted_models = sorted(valid_models, key=lambda x: self.results[x][metric])
                for rank, model in enumerate(sorted_models):
                    scores[model] += len(valid_models) - rank
            else:
                sorted_models = sorted(valid_models, key=lambda x: self.results[x][metric], reverse=True)
                for rank, model in enumerate(sorted_models):
                    scores[model] += len(valid_models) - rank
        
        ranked_models = sorted([(model, score) for model, score in scores.items()], 
                             key=lambda x: x[1], reverse=True)
        for rank, (model, score) in enumerate(ranked_models, 1):
            print(f"   {rank}. {model}: {score} points")
        
        if ranked_models:
            return ranked_models[0][0]
        else:
            return None

    def plot_comparison(self, output_path=None):
        """Create visualization comparing model performance with proper y-axis alignment"""
        if not self.results:
            print("No results to plot. Run evaluate_all_models() first.")
            return
        
        metrics_to_plot = ['jitter', 'stability', 'avg_confidence', 'symmetry_score']
        metric_labels = ['Jitter (Lower Better)', 'Stability', 'Avg Confidence', 'Symmetry Score']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        valid_models = [model for model in self.model_names if model in self.results]
        
        for idx, (metric, label) in enumerate(zip(metrics_to_plot, metric_labels)):
            # Clearing any previous plots
            axes[idx].clear()
            
            values = [self.results[model][metric] for model in valid_models]
            
            # For metrics where higher is better (all except jitter)
            if metric == 'jitter':
                # For jitter, lower is better - we'll plot actual values but highlight the best
                bars = axes[idx].bar(valid_models, values, color='lightcoral', alpha=0.7, edgecolor='darkred', linewidth=1.2)
                
                # Finding the best (lowest) jitter value
                best_value = min(values)
                best_index = values.index(best_value)
                
                # Highlight the best bar
                bars[best_index].set_color('lightgreen')
                bars[best_index].set_edgecolor('darkgreen')
                bars[best_index].set_linewidth(2)
                
                axes[idx].set_title(f'Jitter - Lower is Better\n(Best: {valid_models[best_index]})', fontsize=12, fontweight='bold')
                axes[idx].set_ylabel('Jitter Value')
                
                # Adding value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.0001,
                                f'{value:.6f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
                
                # Setting y-axis to start from 0 for proper alignment
                y_min = min(values) * 0.8  # 20% below the minimum value
                y_max = max(values) * 1.2  # 20% above the maximum value
                axes[idx].set_ylim(bottom=max(0, y_min), top=y_max)
                
            else:
                # For other metrics, higher is better - plot actual values
                bars = axes[idx].bar(valid_models, values, color='lightblue', alpha=0.7, edgecolor='darkblue', linewidth=1.2)
                
                # Finding the best (highest) value
                best_value = max(values)
                best_index = values.index(best_value)
                
                # Highlight the best bar
                bars[best_index].set_color('lightgreen')
                bars[best_index].set_edgecolor('darkgreen')
                bars[best_index].set_linewidth(2)
                
                axes[idx].set_title(f'{label}\n(Best: {valid_models[best_index]})', fontsize=12, fontweight='bold')
                axes[idx].set_ylabel('Score')
                
                # Adding value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
                
                # Setting y-axis to start from 0 for proper alignment
                y_max = max(values) * 1.2  # 20% above the maximum value
                axes[idx].set_ylim(bottom=0, top=y_max)
            
            # Common formatting
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')
            axes[idx].set_axisbelow(True)
            
            # Ensuring bars are properly aligned with y=0
            axes[idx].axhline(y=0, color='black', linewidth=0.8)
        
        plt.tight_layout()
        plt.suptitle('Pose Estimation Model Comparison - Actual Values (Not Normalized)', 
                    fontsize=16, y=1.02, fontweight='bold')
        
        # Adding legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightgreen', edgecolor='darkgreen', label='Best Model'),
            Patch(facecolor='lightblue', edgecolor='darkblue', label='Other Models'),
            Patch(facecolor='lightcoral', edgecolor='darkred', label='Jitter Models')
        ]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Comparison plot saved to: {output_path}")
        
        plt.show()



def main():
    model_folders = [
        'Data_for_comparison/RTMO',     # Pth of RTMO with 17 Key points
        'Data_for_comparison/RTMO26',   # Pth of RTMO with 26 Key points
        'Data_for_comparison/VitPose'   # Pth of VitPOSE with 17 Key points
    ]
    
    model_names = ['RTMO_17kpt', 'RTMO_26kpt', 'VitPOSE']
    
    # Initializing evaluator with folders
    evaluator = PoseModelEvaluator(model_folders, model_names)
    
    # Analyzing data structure first - this will help us understand the NPZ format
    evaluator.analyze_data_structure()
    
    # Running comprehensive evaluation
    evaluator.evaluate_all_models()
    
    # Generating comparison report
    best_model = evaluator.generate_comparison_report()
    
    # Creating visualization
    evaluator.plot_comparison('model_comparison.png')
    
    if best_model:
        print(f"\nEvaluation complete! Best model: {best_model}")
    else:
        print(f"\nEvaluation completed but no best model could be determined.")

if __name__ == "__main__":
    main()