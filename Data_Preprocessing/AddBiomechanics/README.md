# AddBiomechanics Processing and JSON Conversion

We use AddBiomechanics to process C3D motion capture data with an OpenSim model.

Input:
- C3D files
- OpenSim model: markerset/PlugingaitFullBody_fixedmarkers.osim

AddBiomechanics performs inverse kinematics (IK) and computes joint angles.

Output:
- .osim (model)
- .mot (joint angle trajectories)

To obtain marker positions, we convert these outputs to JSON using OpenSim:

Steps:
1. Load .osim model
2. Load .mot motion data
3. Apply joint angles to the model for each frame
4. Compute 3D marker positions
5. Merge segments if needed
6. Downsample (100 FPS → 50 FPS)
7. Save as JSON

JSON format:
{
  "frame": {
    "marker_name": [x, y, z]
  }
}

Script used:
- osim_to_json.py

Pipeline:
C3D → AddBiomechanics → (.osim + .mot) → OpenSim → JSON