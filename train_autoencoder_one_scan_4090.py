import os
import argparse
import gc
import time
from itertools import product
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from generative.networks.nets import AutoencoderKL
from rich.console import Console, Group
from rich.live import Live
from rich.progress import (
    Progress, TextColumn, BarColumn, TaskProgressColumn,
    TimeElapsedColumn, TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text


total_start_time = time.perf_counter()


def format_duration(seconds):
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d} (HH:MM:SS)"


class RobotProgress:
    """A text-only robot and progress bar; no images, GUI, or GPU work."""

    def __init__(self, total, description, console=None):
        self.console = console or Console()
        self.description = description
        self.started_at = time.perf_counter()
        self.finished = False
        self.failed = False
        self.loss_text = "Waiting for the next result..."
        self.progress = Progress(
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(),
            TextColumn("{task.completed:.0f}/{task.total:.0f}"),
            TextColumn("Elapsed"), TimeElapsedColumn(),
            TextColumn("ETA"), TimeRemainingColumn(),
            console=self.console,
            auto_refresh=False,
            expand=True,
        )
        self.task = self.progress.add_task(description, total=total)
        # Refresh in a lightweight CPU thread even during a long GPU step.
        self.live = Live(
            get_renderable=self.render,
            console=self.console,
            refresh_per_second=4,
        )

    def render(self):
        tick = int((time.perf_counter() - self.started_at) * 4)
        blink = not self.finished and tick % 20 in (17, 18)
        eyes = "─ ─" if blink else "▪ ▪"
        if self.finished:
            eyes = "^ ^"
        if self.failed:
            eyes = "! !"
        padding = " " * (1 + (tick // 3) % 2) if not self.finished else " "
        legs = "▐   ▌" if tick % 8 < 4 else "▌   ▐"
        if self.finished:
            legs = "▐   ▌"
        rows = [
            "   ▄",
            " ▄███▄",
            f" █{eyes}█",
            " ▀█▄█▀",
            " ▄█▀█▄",
            f" {legs}",
        ]
        robot = Text("\n".join(padding + row for row in rows), style="bold cyan")
        messages = (
            "Beep boop... learning!",
            "Tiny robot. Big calculations.",
            "Still here. Still beeping.",
        )
        message = messages[(tick // 16) % len(messages)]
        if self.finished:
            message = "Beep! This stage is complete."
        if self.failed:
            message = "Stopped. See the message below."
        heading = Table.grid(padding=(0, 2))
        heading.add_column(width=12, no_wrap=True)
        heading.add_column()
        heading.add_row(robot, Text(f"\n{message}\n\n{self.loss_text}"))
        return Group(heading, self.progress)

    def update(self, completed, total_loss=None, reconstruction_loss=None):
        self.progress.update(self.task, completed=completed)
        if total_loss is not None:
            self.loss_text = (
                f"Loss: {total_loss:.6f} | Reconstruction: {reconstruction_loss:.6f}"
            )
        else:
            self.loss_text = f"Completed: {completed}"

    def __enter__(self):
        self.live.start(refresh=True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.failed = exc_type is not None
        self.finished = not self.failed
        self.progress.stop_task(self.task)
        self.live.stop()
        return False


# ============================================================
# SETTINGS FOR RTX 4090 / 24 GB VRAM (actual VRAM is detected)
# ============================================================

parser = argparse.ArgumentParser(description="One-scan 3D AutoencoderKL test for RTX 4090.")
parser.add_argument(
    "--input",
    default="/home/fabianst/Documents/Ad_heart/data/prepared/CT_cardiac_144x144x144_1p0mm_masked_normalized.nii.gz",
    help="Path to the prepared normalized CT NIfTI.",
)
parser.add_argument(
    "--output-dir",
    default="/home/fabianst/Documents/Ad_heart/data/autoencoder_test",
)
parser.add_argument("--steps", type=int, default=8000)
parser.add_argument("--patch-size", type=int, choices=(64, 80, 96, 128, 144), default=96)
parser.add_argument(
    "--demo-mascot", action="store_true",
    help="Preview the terminal robot for 6 seconds without loading data or using CUDA.",
)
args = parser.parse_args()
if args.demo_mascot:
    with RobotProgress(60, "Robot preview") as preview:
        for step in range(1, 61):
            time.sleep(0.1)
            preview.update(step)
    raise SystemExit(0)
if args.steps < 1:
    parser.error("--steps must be at least 1.")
input_path = os.path.abspath(os.path.expanduser(args.input))
output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
if not os.path.isfile(input_path):
    raise FileNotFoundError(input_path)
os.makedirs(output_dir, exist_ok=True)

# Full scan remains 144^3; smaller patches prevent out-of-memory errors.
patch_size = (args.patch_size,) * 3
training_steps = args.steps
learning_rate = 1e-4
model_config = dict(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=(32, 64, 64),
    latent_channels=4,
    num_res_blocks=1,
    norm_num_groups=8,
    attention_levels=(False, False, False),
    with_encoder_nonlocal_attn=False,
    with_decoder_nonlocal_attn=False,
)


# ============================================================
# DEVICE
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch and check the NVIDIA driver.")
device = torch.device("cuda")
print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print("Currently free VRAM (GiB):", round(free_bytes / 1024**3, 2))
    # Avoid additional convolution autotuning memory during the memory test.
    torch.backends.cudnn.benchmark = False

np.random.seed(42)
torch.manual_seed(42)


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

if not np.isfinite(volume_array).all():
    raise ValueError("The input volume contains NaN or infinite values.")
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
# LARGER 3D AUTOENCODER KL
# ============================================================

# Attention is explicitly disabled at all levels AND in the bottleneck.
# This avoids the high memory cost of global attention over 3D voxels.
use_amp = True


def kl_loss(z_mu, z_sigma):
    # KL is calculated in float32, not float16, for numerical stability.
    z_mu = z_mu.float()
    variance = z_sigma.float().square().clamp_min(1e-8)
    value = 0.5 * torch.sum(
        z_mu.pow(2)
        + variance
        - torch.log(variance)
        - 1,
        dim=[1, 2, 3, 4],
    )
    return torch.mean(value)


def train_step(model, opt, amp_scaler, patch_shape):
    patch = np.ascontiguousarray(get_random_patch(volume_array, patch_shape))
    patch_tensor = torch.from_numpy(patch)[None, None].to(device)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=use_amp):
        reconstruction, z_mu, z_sigma = model(patch_tensor)
    reconstruction_loss = F.l1_loss(reconstruction.float(), patch_tensor.float())
    loss = reconstruction_loss + 1e-6 * kl_loss(z_mu, z_sigma)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss encountered; training stopped.")
    amp_scaler.scale(loss).backward()
    amp_scaler.step(opt)
    amp_scaler.update()
    values = loss.item(), reconstruction_loss.item()
    opt.zero_grad(set_to_none=True)
    return values


# Run a complete first training step, including Adam state allocation.
# On initial OOM, restart from scratch with a smaller patch.
print("Checking memory with forward/backward/optimizer step...")
training_start_time = time.perf_counter()
for candidate in (n for n in (144, 128, 96, 80, 64) if n <= args.patch_size):
    patch_size = (candidate,) * 3
    autoencoder = AutoencoderKL(**model_config).to(device)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    torch.cuda.reset_peak_memory_stats()
    fits = False
    try:
        first_total, first_reconstruction = train_step(
            autoencoder, optimizer, scaler, patch_size
        )
        fits = True
    except torch.cuda.OutOfMemoryError:
        print(f"Not enough free VRAM for {candidate}^3; trying a smaller patch.")
    if fits:
        print("Selected patch size:", patch_size)
        print("Peak allocated VRAM (GiB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))
        break
    del autoencoder, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
else:
    raise RuntimeError("Even 64^3 does not fit. Close other GPU applications and retry.")


# ============================================================
# TRAIN ON RANDOM PATCHES FROM THE SAME SCAN
# ============================================================

print("Starting RTX 4090 one-scan overfitting test...")
print("Training patch size:", patch_size)
print("Model channels:", model_config["num_channels"], "Latent channels:", model_config["latent_channels"])
autoencoder.train()
with RobotProgress(training_steps, "Training") as progress:
    # The successful memory test already completed training step 1.
    progress.update(1, first_total, first_reconstruction)
    for step in range(2, training_steps + 1):
        total_loss, recon_loss = train_step(autoencoder, optimizer, scaler, patch_size)
        progress.update(step, total_loss, recon_loss)

training_seconds = time.perf_counter() - training_start_time
print("Training time (including memory test):", format_duration(training_seconds))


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

    with torch.no_grad(), RobotProgress(
        len(z_starts) * len(y_starts) * len(x_starts), "Reconstruction"
    ) as progress:
        for patch_index, (z, y, x) in enumerate(
            product(z_starts, y_starts, x_starts), start=1
        ):
            patch = volume[z:z + pd, y:y + ph, x:x + pw]
            patch_tensor = torch.from_numpy(np.ascontiguousarray(patch))[None, None].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                # Use the latent mean rather than a random sample at evaluation.
                z_mu, _ = model.encode(patch_tensor)
                reconstructed_patch = model.decode(z_mu)

            reconstructed_patch = torch.clamp(
                reconstructed_patch, 0.0, 1.0
            )
            reconstructed_patch = (
                reconstructed_patch[0, 0].float()
                .detach().cpu().numpy().astype(np.float32)
            )

            result_sum[z:z + pd, y:y + ph, x:x + pw] += reconstructed_patch
            result_count[z:z + pd, y:y + ph, x:x + pw] += 1.0
            del patch_tensor
            progress.update(patch_index)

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
        "target_spacing": reference_image.GetSpacing(),
        "training_patch_size": patch_size,
        "model_config": model_config,
        "training_steps": training_steps,
        "training_seconds": training_seconds,
        "learning_rate": learning_rate,
        "kl_weight": 1e-6,
        "optimizer_state_dict": optimizer.state_dict(),
        "amp_scaler_state_dict": scaler.state_dict(),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "spacing_xyz": reference_image.GetSpacing(),
        "inference": "decode_latent_mean; overlapping patches with uniform averaging",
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
print("Training time (including memory test):", format_duration(training_seconds))
print("Total runtime (loading, training, reconstruction, saving):",
      format_duration(time.perf_counter() - total_start_time))
