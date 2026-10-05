import os
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from generative.networks.nets import AutoencoderKL


# ============================================================
# SETTINGS FOR RTX 4060 LAPTOP / 8 GB VRAM
# ============================================================

input_path = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\prepared\CT_cardiac_144x144x144_1p5mm_masked_normalized.nii.gz"
output_dir = r"C:\Users\fabia\Desktop\SemesterArbeit\TotalSegmentator\autoencoder_test"
os.makedirs(output_dir, exist_ok=True)

# Full scan remains 144^3; smaller patches prevent out-of-memory errors.
patch_size = (96, 96, 96)
training_steps = 8000
learning_rate = 1e-4
print_every = 100


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    torch.backends.cudnn.benchmark = True


# ============================================================
# LOAD ONE PREPARED NIFTI VOLUME
# ============================================================

print("Loading:", input_path)
reference_image = sitk.ReadImage(input_path)
volume_array = sitk.GetArrayFromImage(reference_image).astype(np.float32)

print("Full volume shape [Z, Y, X]:", volume_array.shape)
print("Voxel spacing:", reference_image.GetSpacing())
print("Input range:", volume_array.min(), "to", volume_array.max())

if volume_array.shape != (144, 144, 144):
    raise ValueError(f"Expected a 144x144x144 volume, got {volume_array.shape}")

if volume_array.min() < -0.01 or volume_array.max() > 1.01:
    raise ValueError(
        "The selected input is not normalized to approximately [0, 1]. "
        "Use the masked_normalized NIfTI file."
    )


def get_random_patch(volume, patch_shape):
    starts = []
    for full_size, patch_length in zip(volume.shape, patch_shape):
        if patch_length > full_size:
            raise ValueError("Patch size cannot exceed the input volume size.")
        starts.append(np.random.randint(0, full_size - patch_length + 1))

    z, y, x = starts
    dz, dy, dx = patch_shape
    return volume[z:z + dz, y:y + dy, x:x + dx]


def sliding_starts(full_length, patch_length):
    if patch_length >= full_length:
        return [0]

    values = list(range(0, full_length - patch_length + 1, patch_length // 2))
    last_start = full_length - patch_length
    if values[-1] != last_start:
        values.append(last_start)
    return sorted(set(values))


# ============================================================
# SMALL 3D AUTOENCODER KL
# ============================================================

# Smaller than the MONAI tutorial model; no attention is used.
autoencoder = AutoencoderKL(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=(32, 32, 32),
    latent_channels=2,
    num_res_blocks=1,
    norm_num_groups=8,
    attention_levels=(False, False, False),
).to(device)

optimizer = torch.optim.Adam(autoencoder.parameters(), lr=learning_rate)
use_amp = device.type == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)


def kl_loss(z_mu, z_sigma):
    value = 0.5 * torch.sum(
        z_mu.pow(2)
        + z_sigma.pow(2)
        - torch.log(z_sigma.pow(2) + 1e-8)
        - 1,
        dim=[1, 2, 3, 4],
    )
    return torch.mean(value)


# ============================================================
# TRAIN ON RANDOM PATCHES FROM THE SAME SCAN
# ============================================================

print("Starting 8-GB-safe one-scan overfitting test...")
print("Training patch size:", patch_size)
autoencoder.train()

for step in range(1, training_steps + 1):
    patch_array = get_random_patch(volume_array, patch_size)
    patch_tensor = torch.from_numpy(patch_array)[None, None].to(device)

    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast(enabled=use_amp):
        reconstruction, z_mu, z_sigma = autoencoder(patch_tensor)
        reconstruction_loss = F.l1_loss(
            reconstruction.float(), patch_tensor.float()
        )
        regularization_loss = kl_loss(z_mu, z_sigma)
        loss = reconstruction_loss + 1e-6 * regularization_loss

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    del patch_tensor

    if device.type == "cuda" and step % 50 == 0:
        torch.cuda.empty_cache()

    if step == 1 or step % print_every == 0:
        print(
            f"Step {step:4d}/{training_steps} | "
            f"total={loss.item():.6f} | "
            f"reconstruction={reconstruction_loss.item():.6f}"
        )


# ============================================================
# FULL-VOLUME RECONSTRUCTION USING PATCHES
# ============================================================

def reconstruct_full_volume(model, volume, patch_shape):
    depth, height, width = volume.shape
    pd, ph, pw = patch_shape

    z_starts = sliding_starts(depth, pd)
    y_starts = sliding_starts(height, ph)
    x_starts = sliding_starts(width, pw)

    result_sum = np.zeros_like(volume, dtype=np.float32)
    result_count = np.zeros_like(volume, dtype=np.float32)
    model.eval()

    with torch.no_grad():
        for z in z_starts:
            for y in y_starts:
                for x in x_starts:
                    patch = volume[z:z + pd, y:y + ph, x:x + pw]
                    patch_tensor = torch.from_numpy(patch)[None, None].to(device)

                    with torch.cuda.amp.autocast(enabled=use_amp):
                        reconstructed_patch, _, _ = model(patch_tensor)

                    reconstructed_patch = torch.clamp(
                        reconstructed_patch, 0.0, 1.0
                    )
                    reconstructed_patch = (
                        reconstructed_patch[0, 0]
                        .detach().cpu().numpy().astype(np.float32)
                    )

                    result_sum[z:z + pd, y:y + ph, x:x + pw] += reconstructed_patch
                    result_count[z:z + pd, y:y + ph, x:x + pw] += 1.0
                    del patch_tensor

    return result_sum / np.maximum(result_count, 1.0)


print("Reconstructing the full 144^3 volume patch-by-patch...")
reconstruction_array = reconstruct_full_volume(
    autoencoder, volume_array, patch_size
)

error_array = np.abs(volume_array - reconstruction_array).astype(np.float32)

reconstruction_image = sitk.GetImageFromArray(reconstruction_array)
reconstruction_image.CopyInformation(reference_image)
error_image = sitk.GetImageFromArray(error_array)
error_image.CopyInformation(reference_image)

reconstruction_path = os.path.join(output_dir, "reconstruction_one_scan.nii.gz")
error_path = os.path.join(output_dir, "reconstruction_error_one_scan.nii.gz")
checkpoint_path = os.path.join(output_dir, "autoencoder_one_scan.pt")

sitk.WriteImage(reconstruction_image, reconstruction_path)
sitk.WriteImage(error_image, error_path)

torch.save(
    {
        "model_state_dict": autoencoder.state_dict(),
        "input_path": input_path,
        "target_size": (144, 144, 144),
        "target_spacing": (1.5, 1.5, 1.5),
        "training_patch_size": patch_size,
    },
    checkpoint_path,
)

print()
print("Finished.")
print("Final mean absolute reconstruction error:", float(error_array.mean()))
print("Maximum reconstruction error:", float(error_array.max()))
print("Saved:")
print(reconstruction_path)
print(error_path)
print(checkpoint_path)

