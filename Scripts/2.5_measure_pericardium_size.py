import os
import numpy as np
import SimpleITK as sitk


# Change this to your pericardium mask file
mask_path = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\output\cavities\pericardium.nii.gz"

# Used only to calculate the required crop size
margin_mm = 15.0


mask = sitk.ReadImage(mask_path)
mask = sitk.Cast(mask > 0, sitk.sitkUInt8)

mask_array = sitk.GetArrayFromImage(mask)

if np.count_nonzero(mask_array) == 0:
    raise RuntimeError("The pericardium mask is empty.")

# NumPy/SimpleITK array order is [z, y, x]
z_indices, y_indices, x_indices = np.where(mask_array > 0)

xmin, xmax = x_indices.min(), x_indices.max()
ymin, ymax = y_indices.min(), y_indices.max()
zmin, zmax = z_indices.min(), z_indices.max()

# Bounding-box dimensions in voxels, reported as X, Y, Z
bbox_voxels_xyz = np.array([
    xmax - xmin + 1,
    ymax - ymin + 1,
    zmax - zmin + 1
])

spacing_xyz = np.array(mask.GetSpacing())
bbox_mm_xyz = bbox_voxels_xyz * spacing_xyz

# Add margin on both sides of every axis
required_mm_xyz = bbox_mm_xyz + (2.0 * margin_mm)

# Number of voxels needed at 1.5 mm spacing
reference_spacing = 1.5
required_voxels_at_1p5mm = np.ceil(
    required_mm_xyz / reference_spacing
).astype(int)

print("\nPericardium mask size report")
print("===========================")
print("File:", os.path.basename(mask_path))
print("Full image dimensions (X, Y, Z):", mask.GetSize())
print("Voxel spacing (mm):", tuple(mask.GetSpacing()))
print()
print("Mask bounding box (voxels, X, Y, Z):", tuple(bbox_voxels_xyz))
print("Mask bounding box (mm, X, Y, Z):", tuple(np.round(bbox_mm_xyz, 2)))
print()
print("Margin per side (mm):", margin_mm)
print("Required crop size including margin (mm):", tuple(np.round(required_mm_xyz, 2)))
print(
    "Required crop size at 1.5 mm spacing (voxels):",
    tuple(required_voxels_at_1p5mm)
)
print()
print("Largest required physical dimension (mm):", round(float(required_mm_xyz.max()), 2))
print(
    "Recommended cubic crop at 1.5 mm spacing:",
    int(required_voxels_at_1p5mm.max()),
    "x",
    int(required_voxels_at_1p5mm.max()),
    "x",
    int(required_voxels_at_1p5mm.max())
)

# Centre of the mask in index and physical coordinates
center_index = (
    (xmin + xmax) / 2.0,
    (ymin + ymax) / 2.0,
    (zmin + zmax) / 2.0
)

center_physical = mask.TransformContinuousIndexToPhysicalPoint(center_index)

print("Mask centre index (X, Y, Z):", tuple(np.round(center_index, 2)))
print("Mask centre physical (mm):", tuple(np.round(center_physical, 2)))
print()
print("Comparison with current 144 x 144 x 144 crop at 1.5 mm:")
current_crop_mm = 144 * 1.5
print("Current physical coverage per axis (mm):", current_crop_mm)

if required_mm_xyz.max() <= current_crop_mm:
    print("RESULT: The current 144³ crop is large enough for this mask.")
else:
    print("RESULT: The current 144³ crop is too small for this mask.")

