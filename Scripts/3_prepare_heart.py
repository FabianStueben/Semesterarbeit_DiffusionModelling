import os
import numpy as np
import SimpleITK as sitk


# =========================
# SETTINGS
# =========================

ct_path = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\data\IRM_14-0684_OVERVIEW_1_5_B31S.nii.gz"

pericardium_path = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\output\cavities\pericardium.nii.gz"

output_dir = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\prepared"
os.makedirs(output_dir, exist_ok=True)

# Final output volume
target_size = (144, 144, 144)
target_spacing = (1.5, 1.5, 1.5)

# Crop margin around the pericardium
margin_mm = 15.0

# Internal mask buffer:
# 3 voxels × 1.5 mm = 4.5 mm
puffer_voxels = 3

# HU normalization range
hu_min = -200
hu_max = 150


# =========================
# FUNCTIONS
# =========================

def geometry_equal(image1, image2):
    return (
        image1.GetSize() == image2.GetSize()
        and np.allclose(image1.GetSpacing(), image2.GetSpacing())
        and np.allclose(image1.GetOrigin(), image2.GetOrigin())
        and np.allclose(image1.GetDirection(), image2.GetDirection())
    )


def resample_to_grid(
    image,
    output_size,
    output_spacing,
    output_origin,
    output_direction,
    interpolator,
    default_value,
    output_pixel_type
):
    resampler = sitk.ResampleImageFilter()

    resampler.SetSize(output_size)
    resampler.SetOutputSpacing(output_spacing)
    resampler.SetOutputOrigin(output_origin)
    resampler.SetOutputDirection(output_direction)
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetOutputPixelType(output_pixel_type)
    resampler.SetTransform(
        sitk.Transform(3, sitk.sitkIdentity)
    )

    return resampler.Execute(image)


# =========================
# LOAD CT AND MASK
# =========================

print("Loading CT and pericardium mask...")

ct = sitk.ReadImage(ct_path)
pericardium = sitk.ReadImage(pericardium_path)

ct = sitk.Cast(ct, sitk.sitkFloat32)

print("Original CT size:", ct.GetSize())
print("Original CT spacing:", ct.GetSpacing())


# =========================
# ALIGN MASK TO CT
# =========================

if not geometry_equal(ct, pericardium):
    print("Resampling pericardium mask to CT geometry...")

    pericardium = sitk.Resample(
        pericardium,
        ct,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8
    )

# Binarize mask
pericardium = sitk.Cast(pericardium > 0, sitk.sitkUInt8)

mask_array_original = sitk.GetArrayFromImage(pericardium)

if np.count_nonzero(mask_array_original) == 0:
    raise RuntimeError(
        "The pericardium mask is empty. Check the mask file and alignment."
    )


# =========================
# FIND MASK CENTER
# =========================

# SimpleITK NumPy order: [z, y, x]
z_indices, y_indices, x_indices = np.where(mask_array_original > 0)

xmin, xmax = x_indices.min(), x_indices.max()
ymin, ymax = y_indices.min(), y_indices.max()
zmin, zmax = z_indices.min(), z_indices.max()

center_index = (
    (xmin + xmax) / 2.0,
    (ymin + ymax) / 2.0,
    (zmin + zmax) / 2.0
)

center_physical = ct.TransformContinuousIndexToPhysicalPoint(
    center_index
)

print("Pericardium center:", center_physical)


# =========================
# CHECK CROP SIZE
# =========================

mask_bbox_size_voxels = np.array([
    xmax - xmin + 1,
    ymax - ymin + 1,
    zmax - zmin + 1
])

mask_bbox_size_mm = (
    mask_bbox_size_voxels * np.array(ct.GetSpacing())
)

crop_size_mm = (
    np.array(target_size) * np.array(target_spacing)
)

required_size_mm = mask_bbox_size_mm + 2.0 * margin_mm

if np.any(crop_size_mm < required_size_mm):
    print()
    print("WARNING: Crop may be too small.")
    print("Available crop size in mm:", crop_size_mm)
    print("Required size in mm:", required_size_mm)
    print()


# =========================
# CALCULATE OUTPUT ORIGIN
# =========================

direction_matrix = np.array(
    ct.GetDirection()
).reshape(3, 3)

half_extent = (
    (np.array(target_size) - 1)
    * np.array(target_spacing)
    / 2.0
)

origin_offset = direction_matrix @ half_extent

output_origin = (
    np.array(center_physical) - origin_offset
)

output_origin = tuple(output_origin.tolist())


# =========================
# RESAMPLE CT
# =========================

print("Resampling CT...")

cropped_ct = resample_to_grid(
    image=ct,
    output_size=target_size,
    output_spacing=target_spacing,
    output_origin=output_origin,
    output_direction=ct.GetDirection(),
    interpolator=sitk.sitkLinear,
    default_value=hu_min,
    output_pixel_type=sitk.sitkFloat32
)


# =========================
# RESAMPLE ORIGINAL MASK
# =========================

print("Resampling original pericardium mask...")

cropped_pericardium = resample_to_grid(
    image=pericardium,
    output_size=target_size,
    output_spacing=target_spacing,
    output_origin=output_origin,
    output_direction=ct.GetDirection(),
    interpolator=sitk.sitkNearestNeighbor,
    default_value=0,
    output_pixel_type=sitk.sitkUInt8
)

cropped_pericardium = sitk.Cast(
    cropped_pericardium > 0,
    sitk.sitkUInt8
)


# =========================
# CREATE INTERNAL PUFFER
# =========================

print(
    "Creating mask buffer:",
    puffer_voxels,
    "voxels =",
    puffer_voxels * target_spacing[0],
    "mm"
)

padded_pericardium = sitk.BinaryDilate(
    cropped_pericardium,
    [puffer_voxels, puffer_voxels, puffer_voxels],
    sitk.sitkBall,
    1
)

padded_pericardium = sitk.Cast(
    padded_pericardium > 0,
    sitk.sitkUInt8
)


# =========================
# CONVERT TO NUMPY
# =========================

ct_array = sitk.GetArrayFromImage(
    cropped_ct
).astype(np.float32)

padded_mask_array = sitk.GetArrayFromImage(
    padded_pericardium
) > 0


# =========================
# HU NORMALIZATION
# =========================

# Clip HU values to [-1000, 1500]
ct_clipped = np.clip(
    ct_array,
    hu_min,
    hu_max
)

# Convert to [0, 1]
ct_normalized_array = (
    (ct_clipped - hu_min)
    / (hu_max - hu_min)
).astype(np.float32)


# =========================
# MASKED NORMALIZED OUTPUT
# =========================

# Inside padded mask: normalized CT values
# Outside padded mask: 0.0
masked_normalized_array = np.where(
    padded_mask_array,
    ct_normalized_array,
    0.0
).astype(np.float32)


# =========================
# CONVERT OUTPUTS BACK TO IMAGES
# =========================

masked_normalized_ct = sitk.GetImageFromArray(
    masked_normalized_array
)

masked_normalized_ct.CopyInformation(cropped_ct)


# =========================
# OUTPUT FILENAMES
# =========================

base_name = "cardiac_144x144x144_1p5mm"

original_hu_path = os.path.join(
    output_dir,
    f"CT_{base_name}_HU.nii.gz"
)

masked_normalized_path = os.path.join(
    output_dir,
    f"CT_{base_name}_masked_normalized.nii.gz"
)

original_mask_path = os.path.join(
    output_dir,
    f"pericardium_{base_name}.nii.gz"
)


# =========================
# SAVE ONLY THREE FILES
# =========================

print("Saving original HU crop...")

sitk.WriteImage(
    cropped_ct,
    original_hu_path
)

print("Saving masked normalized crop...")

sitk.WriteImage(
    masked_normalized_ct,
    masked_normalized_path
)

print("Saving original pericardium mask without puffer...")

sitk.WriteImage(
    cropped_pericardium,
    original_mask_path
)


# =========================
# FINAL REPORT
# =========================

print()
print("Finished successfully.")
print("Output dimensions:", cropped_ct.GetSize())
print("Output spacing:", cropped_ct.GetSpacing())
print("HU range:", hu_min, "to", hu_max)
print("Internal mask puffer:", puffer_voxels, "voxels")
print("Physical puffer:", puffer_voxels * target_spacing[0], "mm")
print()
print("Created files:")
print(original_hu_path)
print(masked_normalized_path)
print(original_mask_path)