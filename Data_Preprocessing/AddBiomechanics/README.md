# AddBiomechanics and C3D Interpolation Pipeline

## Overview

This project processes motion capture C3D data in multiple stages:

1. AddBiomechanics processing  
2. Interpolation and trajectory cleaning  
3. Evaluation  

The goal is to start from raw or trimmed C3D files, process them with AddBiomechanics using a fixed OpenSim model, extract angles, clean marker trajectories using the implementation folder, and evaluate the results.

---

## 1. AddBiomechanics

We use AddBiomechanics to process C3D motion capture data.

Links:  
https://addbiomechanics.org/  
https://addbiomechanics.org/faq.html  

### OpenSim model used

markerset/PlugingaitFullBody_fixedmarkers.osim  

### Output

After AddBiomechanics, we obtain:  
- joint angles  
- processed biomechanical outputs  

---

## 2. Interpolation and Cleaning

After AddBiomechanics, we use the code in the implementation folder to clean marker trajectories.

### Steps

- Read C3D file  
- Extract marker trajectories  
- Apply Gaussian smoothing  
- Interpolate missing values  
- Check interpolation quality  
- Freeze corrupted tail  
- Recombine markers  
- Clamp unrealistic values  
- Apply final smoothing  
- Save cleaned C3D  
- Verify output  

### Important functions

interpolate_missing_hybrid → fills missing values  
check_interpolation_quality → checks interpolation quality  
freeze_tail → prevents unstable tail behaviour  

---

## 3. Evaluation

We use the following scripts:

- Calculate_Angles.py  
- Calculate_MPJAE.py  

Calculate_Angles.py → computes joint/pose angles  

Calculate_MPJAE.py → computes Mean Per Joint Angle Error (MPJAE) by comparing predicted NPZ outputs with ground truth joint angle data  

---

## Processing Flow

C3D data → AddBiomechanics → angles → interpolation → cleaned C3D → evaluation  

---

## Example Structure

project/  
├── implementation/  
├── markerset/  
│   └── PlugingaitFullBody_fixedmarkers.osim  
├── evaluation/  
│   ├── Calculate_Angles.py  
│   └── Calculate_MPJAE.py  
├── data/  
│   ├── trimmed_data/  
│   └── interpolated_data/  

---

## Run

python interpolation_pipeline.py /path/to/trimmed_data /path/to/interpolated_data  

---

## Summary

- AddBiomechanics for C3D processing  
- PlugingaitFullBody_fixedmarkers.osim model  
- implementation folder for interpolation  
- Calculate_Angles.py and Calculate_MPJAE.py for evaluation  

Workflow:  
C3D → AddBiomechanics → angles → interpolation → evaluation  
