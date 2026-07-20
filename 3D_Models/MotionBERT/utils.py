import torch
from torch.autograd import Variable
import numpy as np
import os
import time
import hashlib
import glob
import torch.nn as nn
from einops import rearrange, repeat

class AccumLoss(object):
    """Accumulate loss values"""
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

# def get_varialbe(split, target):
#     num = len(target)
#     var = []
#     if split == 'train':
#         for i in range(num):
#             temp = Variable(target[i], requires_grad=False).contiguous().type(torch.cuda.FloatTensor)
#             var.append(temp)
#     else:
#         for i in range(num):
#             temp = Variable(target[i]).contiguous().cuda().type(torch.cuda.FloatTensor)
#             var.append(temp)
#     return var

from torch.autograd import Variable
import torch

def get_varialbe(split, target, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    var = []
    for i in range(len(target)):
        temp = Variable(target[i], requires_grad=(split == 'train')).contiguous().to(device).float()
        var.append(temp)
    return var



def print_error(data_type, action_error_sum, is_train):
    """Print comprehensive error summary"""
    mean_error_all = {'p1': 0.0, 'p2': 0.0, 'pck': 0.0, 'auc': 0.0, 'vel': 0.0}
    mean_error_each = {'p1': {}, 'p2': {}, 'pck': {}, 'auc': {}, 'vel': {}}
    
    for action, value in action_error_sum.items():
        if action == 'custom' or action in action_error_sum:
            p1 = action_error_sum[action]['p1'].avg * 1000
            p2 = action_error_sum[action]['p2'].avg * 1000
            pck = action_error_sum[action]['pck'].avg * 100
            auc = action_error_sum[action]['auc'].avg
            vel = action_error_sum[action]['vel'].avg * 1000 if action_error_sum[action]['vel'].count > 0 else 0.0
            
            mean_error_all['p1'] += p1
            mean_error_all['p2'] += p2
            mean_error_all['pck'] += pck
            mean_error_all['auc'] += auc
            if vel > 0:
                mean_error_all['vel'] += vel
            
            mean_error_each['p1'][action] = p1
            mean_error_each['p2'][action] = p2
            mean_error_each['pck'][action] = pck
            mean_error_each['auc'][action] = auc
            mean_error_each['vel'][action] = vel
    
    # Calculate averages
    num_actions = len(action_error_sum)
    mean_error_all['p1'] /= num_actions
    mean_error_all['p2'] /= num_actions
    mean_error_all['pck'] /= num_actions
    mean_error_all['auc'] /= num_actions
    if mean_error_all['vel'] > 0:
        mean_error_all['vel'] /= num_actions
    
    # Print results based on dataset type
    if not is_train:
        print("\n" + "="*80)
        print(" " * 30 + "EVALUATION RESULTS")
        print("="*80)
        
        if data_type == 'h36m' or data_type == 'custom':
            print(f"\n{'Action':<20} {'MPJPE (P1)':<15} {'P-MPJPE (P2)':<15} {'PCK':<10} {'AUC':<10}")
            print("-" * 80)
            for action in action_error_sum.keys():
                print(f"{action:<20} {mean_error_each['p1'][action]:>10.2f} mm  "
                      f"{mean_error_each['p2'][action]:>10.2f} mm  "
                      f"{mean_error_each['pck'][action]:>6.2f}%  "
                      f"{mean_error_each['auc'][action]:>8.4f}")
            
            print("-" * 80)
            print(f"{'AVERAGE':<20} {mean_error_all['p1']:>10.2f} mm  "
                  f"{mean_error_all['p2']:>10.2f} mm  "
                  f"{mean_error_all['pck']:>6.2f}%  "
                  f"{mean_error_all['auc']:>8.4f}")
            
            if mean_error_all['vel'] > 0:
                print(f"\nVelocity Error: {mean_error_all['vel']:.2f} mm")
            
        elif data_type == '3dhp':
            print(f"\n{'Action':<20} {'PCK':<10} {'AUC':<10} {'MPJPE (P1)':<15} {'P-MPJPE (P2)':<15}")
            print("-" * 80)
            for action in action_error_sum.keys():
                print(f"{action:<20} {mean_error_each['pck'][action]:>6.2f}%  "
                      f"{mean_error_each['auc'][action]:>8.4f}  "
                      f"{mean_error_each['p1'][action]:>10.2f} mm  "
                      f"{mean_error_each['p2'][action]:>10.2f} mm")
            
            print("-" * 80)
            print(f"{'AVERAGE':<20} {mean_error_all['pck']:>6.2f}%  "
                  f"{mean_error_all['auc']:>8.4f}  "
                  f"{mean_error_all['p1']:>10.2f} mm  "
                  f"{mean_error_all['p2']:>10.2f} mm")
        
        print("="*80 + "\n")
    
    return mean_error_all['p1'], mean_error_all['p2'], mean_error_all['pck'], mean_error_all['auc']


def print_error_action(action_error_sum, is_train, data_type):
    mean_error_each = {'p1': 0.0, 'p2': 0.0, 'pck': 0.0, 'auc': 0.0}
    mean_error_all  = {'p1': AccumLoss(), 'p2': AccumLoss(), 'pck': AccumLoss(), 'auc': AccumLoss()}

    if not is_train:
        if data_type.startswith('3dhp'):
            print("{0:=^12} {1:=^10} {2:=^8} {3:=^8} {4:=^8}".format("Action", "p#1 mm", "p#2 mm", "PCK", "AUC"))
        else:
            print("{0:=^12} {1:=^10} {2:=^8}".format("Action", "p#1 mm", "p#2 mm"))

    for action, value in action_error_sum.items():
        if not is_train:
            print("{0:<12} ".format(action), end="")
            
        mean_error_each['p1'] = action_error_sum[action]['p1'].avg * 1000.0
        mean_error_all['p1'].update(mean_error_each['p1'], 1)

        mean_error_each['p2'] = action_error_sum[action]['p2'].avg * 1000.0
        mean_error_all['p2'].update(mean_error_each['p2'], 1)

        mean_error_each['pck'] = action_error_sum[action]['pck'].avg * 100.0
        mean_error_all['pck'].update(mean_error_each['pck'], 1)

        mean_error_each['auc'] = action_error_sum[action]['auc'].avg * 100.0
        mean_error_all['auc'].update(mean_error_each['auc'], 1)

        if not is_train:
            if data_type.startswith('3dhp'):
                print("{0:>6.2f} {1:>10.2f} {2:>10.2f} {3:>10.2f}".format(
                    mean_error_each['p1'], mean_error_each['p2'], 
                    mean_error_each['pck'], mean_error_each['auc']))
            else:
                print("{0:>6.2f} {1:>10.2f}".format(mean_error_each['p1'], mean_error_each['p2']))

    if not is_train:
        if data_type.startswith('3dhp'):
            print("{0:<12} {1:>6.2f} {2:>10.2f} {3:>10.2f} {4:>10.2f}".format("Average", 
                mean_error_all['p1'].avg, mean_error_all['p2'].avg,
                mean_error_all['pck'].avg, mean_error_all['auc'].avg))
        else:
            print("{0:<12} {1:>6.2f} {2:>10.2f}".format("Average", mean_error_all['p1'].avg, \
                mean_error_all['p2'].avg))

    if data_type.startswith('3dhp'):
        return mean_error_all['p1'].avg, mean_error_all['p2'].avg,  \
                mean_error_all['pck'].avg, mean_error_all['auc'].avg
    else:
        return mean_error_all['p1'].avg, mean_error_all['p2'].avg, 0, 0


def save_model(args, epoch, mpjpe, model, model_name):
    os.makedirs(args.checkpoint, exist_ok=True)

    if os.path.exists(args.previous_name):
        os.remove(args.previous_name)

    previous_name = '%s/%s_%d_%d.pth' % (args.checkpoint, model_name, epoch, mpjpe * 100)
    torch.save(model.state_dict(), previous_name)
    
    return previous_name

def define_error_list(actions):
    """Define error dictionary with all metrics"""
    error_sum = {}
    for action in actions:
        error_sum[action] = {
            'p1': AccumLoss(),  # MPJPE
            'p2': AccumLoss(),  # P-MPJPE
            'pck': AccumLoss(), # PCK
            'auc': AccumLoss(), # AUC
            'vel': AccumLoss()  # Velocity error
        }
    return error_sum


def deterministic_random(min_value, max_value, data):
    digest = hashlib.sha256(data.encode()).digest()
    raw_value = int.from_bytes(digest[:4], byteorder='little', signed=False)
    return int(raw_value / (2 ** 32 - 1) * (max_value - min_value)) + min_value


def define_actions( action ):
  actions = ["Directions","Discussion","Eating","Greeting",
           "Phoning","Photo","Posing","Purchases",
           "Sitting","SittingDown","Smoking","Waiting",
           "WalkDog","Walking","WalkTogether"]

  if action == "All" or action == "all" or action == '*':
    return actions

  if not action in actions:
    raise( ValueError, "Unrecognized action: %s" % action )

  return [action]
  

def define_actions_3dhp( action, train ):
  if train:
    actions = ["Seq1", "Seq2"]
  else:
    actions = ["Seq1"]

    return actions


def Load_model(args, model, model_refine=None):
    model_paths = sorted(glob.glob(os.path.join(args.previous_dir, '*.pth')))
    model_path = model_paths[0]
    print(model_path)

    pre_dict = torch.load(model_path)
    model_dict = model.state_dict()

    state_dict = {k: v for k, v in pre_dict.items() if k in model_dict.keys()}
    model_dict.update(state_dict)
    model.load_state_dict(model_dict)

    # Reload refine model
    if args.refine_reload:
        refine_path = model_paths[1]
        print(refine_path)

        pre_dict_refine = torch.load(refine_path)

        refine_dict = model_refine.state_dict()
        state_dict = {k: v for k, v in pre_dict_refine.items() if k in refine_dict.keys()}
        refine_dict.update(state_dict)
        model_refine.load_state_dict(refine_dict)


