import torch
import numpy as np


def mpjpe(predicted, target):
    """Mean Per Joint Position Error"""
    assert predicted.shape == target.shape
    return torch.mean(torch.norm(predicted - target, dim=-1))


def per_joint_mpjpe(predicted, target):
    """MPJPE per joint - returns array of errors for each joint"""
    assert predicted.shape == target.shape
    errors = torch.norm(predicted - target, dim=-1)
    
    if errors.dim() == 3:  # (B, T, J)
        return errors.mean(dim=(0, 1))
    else:  # (B, J)
        return errors.mean(dim=0)


def velocity_error(predicted, target):
    """Velocity error - measures smoothness of motion"""
    assert predicted.shape == target.shape
    
    if predicted.dim() == 3:  # Single frame
        return torch.tensor(0.0)
    
    pred_vel = predicted[:, 1:] - predicted[:, :-1]
    target_vel = target[:, 1:] - target[:, :-1]
    
    return torch.mean(torch.norm(pred_vel - target_vel, dim=-1))


def pck(predicted, target, threshold=0.15):
    """
    Percentage of Correct Keypoints
    
    For normalized H36M-scale data:
    threshold = 0.15 meters (150mm)
    """
    assert predicted.shape == target.shape
    
    # Handle both single frame (N, 17, 3) and temporal (N, T, 17, 3) data
    if predicted.dim() == 3:
        dis = torch.norm(predicted - target, dim=2)  # Shape: (N, 17)
        joints_num = predicted.shape[1]
        frame_num = 1
    else:
        dis = torch.norm(predicted - target, dim=3)  # Shape: (N, T, 17)
        joints_num = predicted.shape[2]
        frame_num = predicted.shape[1]
    
    # Threshold in meters
    t = torch.tensor([threshold], dtype=dis.dtype, device=dis.device)
    
    # Count joints within threshold
    out = (dis < t).float()
    pck_value = out.sum() / (joints_num * frame_num * predicted.shape[0])
    
    return pck_value


def auc(predicted, target, max_threshold=0.5):
    """
    Area Under Curve for PCK at different thresholds
    
    For normalized H36M-scale data:
    max_threshold = 0.5 meters (500mm)
    """
    assert predicted.shape == target.shape
    
    # Handle both single frame and temporal data
    if predicted.dim() == 3:
        dis = torch.norm(predicted - target, dim=2)
        joints_num = predicted.shape[1]
        frame_num = 1
    else:
        dis = torch.norm(predicted - target, dim=3)
        joints_num = predicted.shape[2]
        frame_num = predicted.shape[1]
    
    outall = 0.0
    threshold_steps = 50
    
    for i in range(threshold_steps):
        # Evenly spaced thresholds from 0 to max_threshold
        t_val = (float(i) / threshold_steps) * max_threshold
        t = torch.tensor([t_val], dtype=dis.dtype, device=dis.device)
        
        out = (dis < t).float()
        outall += out.sum() / (joints_num * frame_num * predicted.shape[0])
    
    auc_value = outall / threshold_steps
    return auc_value


def test_calculation(predicted, target, action, error_sum, data_type, subject):
    """Calculate all metrics"""
    # Always calculate basic metrics
    error_sum = mpjpe_by_action_p1(predicted, target, action, error_sum)
    error_sum = mpjpe_by_action_p2(predicted, target, action, error_sum)
    
    # Add PCK and AUC for all datasets including custom
    error_sum = mpjpe_by_action_pck(predicted, target, action, error_sum)
    error_sum = mpjpe_by_action_auc(predicted, target, action, error_sum)
    
    # Add velocity error if temporal data
    if predicted.dim() == 4 and predicted.shape[1] > 1:
        error_sum = mpjpe_by_action_velocity(predicted, target, action, error_sum)
    
    return error_sum


def mpjpe_by_action_p1(predicted, target, action, action_error_sum):
    """MPJPE (Protocol 1)"""
    assert predicted.shape == target.shape
    num = predicted.size(0)
    
    if predicted.dim() == 3:
        dist = torch.norm(predicted - target, dim=2).mean(dim=1)
    else:
        dist = torch.norm(predicted - target, dim=3).mean(dim=(1, 2))

    if len(set(list(action))) == 1:
        end_index = action[0].find(' ')
        if end_index != -1:
            action_name = action[0][:end_index]
        else:
            action_name = action[0]
        action_error_sum[action_name]['p1'].update(torch.mean(dist).item() * num, num)
    else:
        for i in range(num):
            end_index = action[i].find(' ')
            if end_index != -1:
                action_name = action[i][:end_index]
            else:
                action_name = action[i]
            action_error_sum[action_name]['p1'].update(dist[i].item(), 1)

    return action_error_sum


def mpjpe_by_action_p2(predicted, target, action, action_error_sum):
    """P-MPJPE (Protocol 2) - Procrustes aligned"""
    assert predicted.shape == target.shape
    num = predicted.size(0)
    
    pred_np = predicted.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    pred_np = pred_np.squeeze(1) if pred_np.shape[1] == 1 else pred_np.reshape(num, -1, 3)
    target_np = target_np.squeeze(1) if target_np.shape[1] == 1 else target_np.reshape(num, -1, 3)
    
    pmpjpe_values = []
    for i in range(num):
        pmpjpe = p_mpjpe(pred_np[i:i+1], target_np[i:i+1])
        pmpjpe_values.append(pmpjpe[0])
    
    if len(set(list(action))) == 1:
        end_index = action[0].find(' ')
        if end_index != -1:
            action_name = action[0][:end_index]
        else:
            action_name = action[0]
        action_error_sum[action_name]['p2'].update(np.mean(pmpjpe_values) * num, num)
    else:
        for i in range(num):
            end_index = action[i].find(' ')
            if end_index != -1:
                action_name = action[i][:end_index]
            else:
                action_name = action[i]
            action_error_sum[action_name]['p2'].update(pmpjpe_values[i], 1)
    
    return action_error_sum


def mpjpe_by_action_pck(predicted, target, action, action_error_sum):
    """
    PCK metric by action
    
    CRITICAL FIX: PCK is already a percentage (averaged over all joints/samples)
    We should NOT divide by batch size again!
    """
    assert predicted.shape == target.shape
    num = predicted.size(0)
    
    # Calculate PCK for the entire batch
    pck_value = pck(predicted, target, threshold=0.15)

    if len(set(list(action))) == 1:
        end_index = action[0].find(' ')
        if end_index != -1:
            action_name = action[0][:end_index]
        else:
            action_name = action[0]
        
        # FIXED: Update with full value, counted for all samples
        # PCK is already averaged, so we multiply by num to get total, then divide by num in AccumLoss
        action_error_sum[action_name]['pck'].update(pck_value.item() * num, num)
    else:
        # For batches with multiple actions, we can't easily separate PCK per action
        # So we distribute equally (this is an approximation)
        for i in range(num):
            end_index = action[i].find(' ')
            if end_index != -1:
                action_name = action[i][:end_index]
            else:
                action_name = action[i]
            # Each sample gets the batch PCK value
            action_error_sum[action_name]['pck'].update(pck_value.item(), 1/num)
            
    return action_error_sum


def mpjpe_by_action_auc(predicted, target, action, action_error_sum):
    """
    AUC metric by action
    
    CRITICAL FIX: AUC is already a percentage (averaged over all joints/samples/thresholds)
    We should NOT divide by batch size again!
    """
    assert predicted.shape == target.shape
    num = predicted.size(0)
    
    # Calculate AUC for the entire batch
    auc_value = auc(predicted, target, max_threshold=0.5)

    if len(set(list(action))) == 1:
        end_index = action[0].find(' ')
        if end_index != -1:
            action_name = action[0][:end_index]
        else:
            action_name = action[0]
        
        # FIXED: Update with full value, counted for all samples
        action_error_sum[action_name]['auc'].update(auc_value.item() * num, num)
    else:
        # For batches with multiple actions, distribute equally
        for i in range(num):
            end_index = action[i].find(' ')
            if end_index != -1:
                action_name = action[i][:end_index]
            else:
                action_name = action[i]
            # Each sample gets the batch AUC value
            action_error_sum[action_name]['auc'].update(auc_value.item(), 1/num)
            
    return action_error_sum


def mpjpe_by_action_velocity(predicted, target, action, action_error_sum):
    """Velocity error by action"""
    assert predicted.shape == target.shape
    num = predicted.size(0)
    vel_error = velocity_error(predicted, target)
    
    if vel_error == 0:
        return action_error_sum

    if len(set(list(action))) == 1:
        end_index = action[0].find(' ')
        if end_index != -1:
            action_name = action[0][:end_index]
        else:
            action_name = action[0]
        action_error_sum[action_name]['vel'].update(vel_error.item() * num, num)
    else:
        for i in range(num):
            end_index = action[i].find(' ')
            if end_index != -1:
                action_name = action[i][:end_index]
            else:
                action_name = action[i]
            action_error_sum[action_name]['vel'].update(vel_error.item(), 1)
            
    return action_error_sum


def p_mpjpe(predicted, target):
    """Procrustes MPJPE"""
    assert predicted.shape == target.shape

    muX = np.mean(target, axis=1, keepdims=True)
    muY = np.mean(predicted, axis=1, keepdims=True)

    X0 = target - muX
    Y0 = predicted - muY

    normX = np.sqrt(np.sum(X0 ** 2, axis=(1, 2), keepdims=True))
    normY = np.sqrt(np.sum(Y0 ** 2, axis=(1, 2), keepdims=True))

    X0 /= normX
    Y0 /= normY

    H = np.matmul(X0.transpose(0, 2, 1), Y0)
    U, s, Vt = np.linalg.svd(H)
    V = Vt.transpose(0, 2, 1)
    R = np.matmul(V, U.transpose(0, 2, 1))

    sign_detR = np.sign(np.expand_dims(np.linalg.det(R), axis=1))
    V[:, :, -1] *= sign_detR
    s[:, -1] *= sign_detR.flatten()
    R = np.matmul(V, U.transpose(0, 2, 1))

    tr = np.expand_dims(np.sum(s, axis=1, keepdims=True), axis=2)

    a = tr * normX / normY 
    t = muX - a * np.matmul(muY, R)

    predicted_aligned = a * np.matmul(predicted, R) + t

    return np.mean(np.linalg.norm(predicted_aligned - target, axis=len(target.shape) - 1), axis=len(target.shape) - 2)