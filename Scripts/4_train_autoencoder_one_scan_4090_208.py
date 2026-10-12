import os
import argparse
import time
from itertools import product
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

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
        # Pixel robot inspired by the reference: antenna, wide screen head,
        # happy eyes, striped arms and a vented chest. No image files are used.
        width, height = 21, 26
        pixels = [[False] * width for _ in range(height)]

        def rect(x0, y0, x1, y1, value=True):
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    pixels[y][x] = value

        rect(9, 0, 11, 1)
        rect(10, 0, 10, 0, False)  # antenna light
        rect(4, 2, 16, 2)
        rect(3, 3, 17, 3)
        rect(2, 4, 2, 12)
        rect(18, 4, 18, 12)
        rect(3, 13, 17, 13)
        rect(3, 4, 17, 4)
        rect(5, 6, 15, 10)  # solid screen with cutout eyes and smile
        for eye_x in (7, 13):
            if self.failed:
                rect(eye_x, 7, eye_x, 8, False)
                rect(eye_x, 10, eye_x, 10, False)
            elif blink:
                rect(eye_x - 1, 8, eye_x + 1, 8, False)
            else:
                rect(eye_x, 7, eye_x, 7, False)
                rect(eye_x - 1, 8, eye_x - 1, 8, False)
                rect(eye_x + 1, 8, eye_x + 1, 8, False)
        rect(9, 9, 11, 9, False)
        rect(8, 14, 12, 14)
        rect(7, 15, 13, 15)
        rect(5, 16, 15, 16)
        rect(5, 17, 5, 22)
        rect(15, 17, 15, 22)
        rect(5, 22, 15, 22)
        for y in (17, 19, 21):
            rect(1, y, 3, y)
            rect(17, y, 19, y)
        for x in (8, 10, 12):
            rect(x, 18, x, 20)
        rect(6, 23, 8, 24)
        rect(12, 23, 14, 24)
        stride = 0 if self.finished or self.failed else (tick // 4) % 2
        rect(5 + stride, 25, 8 + stride, 25)
        rect(12 - stride, 25, 15 - stride, 25)

        # Two pixel rows per terminal row keep the mascot compact.
        glyphs = {(False, False): " ", (True, False): "▀",
                  (False, True): "▄", (True, True): "█"}
        padding = " " if self.finished or self.failed else " " * (1 + (tick // 3) % 2)
        rows = [padding + "".join(glyphs[(pixels[y][x], pixels[y + 1][x])]
                                   for x in range(width))
                for y in range(0, height, 2)]
        robot = Text("\n".join(rows), style="bold bright_blue")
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
        heading.add_column(width=25, no_wrap=True)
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
    default="/home/fabianst/Documents/Semesterarbeit_DiffusionModelling/data/prepared/IRM_15-1148/CT_IRM_15-1148_cardiac_208x208x208_1p0mm_masked_normalized.nii.gz",
    help="Path to the prepared normalized CT NIfTI.",
)
parser.add_argument(
    "--output-dir",
    default="/home/fabianst/Documents/Semesterarbeit_DiffusionModelling/data/autoencoder_test/IRM_15-1148_full208_1p0",
)
parser.add_argument("--steps", type=int, default=8000)
parser.add_argument("--channels", type=int, nargs=3, default=(32, 64, 64),
                    metavar=("C1", "C2", "C3"),
                    help="Feature channels per level. Each must be a positive multiple of 8.")
parser.add_argument("--patch-size", type=int, choices=(208,), default=208,
                    help="Full 208 cubed volume; smaller-patch fallback is disabled.")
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
if any(n < 8 or n % 8 for n in args.channels):
    parser.error("Each --channels value must be a positive multiple of 8.")
input_path = os.path.abspath(os.path.expanduser(args.input))
output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
if not os.path.isfile(input_path):
    raise FileNotFoundError(input_path)
os.makedirs(output_dir, exist_ok=True)

# Every training step uses the complete 208^3 volume. No smaller-patch fallback.
patch_size = (args.patch_size,) * 3
training_steps = args.steps
learning_rate = 1e-4
model_config = dict(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=tuple(args.channels),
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

if volume_array.shape != (208, 208, 208):
    raise ValueError(f"Expected a 208x208x208 volume, got {volume_array.shape}")

if not np.allclose(reference_image.GetSpacing(), (1.0, 1.0, 1.0), rtol=0, atol=1e-5):
    raise ValueError(f"Expected 1 mm spacing, got {reference_image.GetSpacing()}")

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


def enable_block_checkpointing(model):
    """Checkpoint native blocks without changing module names or state_dict keys."""
    # Avoid nesting this inside any built-in encoder/decoder-wide checkpointing.
    if hasattr(model, "use_checkpointing"):
        model.use_checkpointing = False
    stacks = (model.encoder, model.decoder)
    if any(not hasattr(stack, "blocks") for stack in stacks):
        raise RuntimeError("This AutoencoderKL version lacks encoder/decoder.blocks.")

    def wrap_forward(block):
        # Each factory invocation captures its own block and bound forward.
        # Do not capture a shared loop variable: backward must rerun the same block.
        original_forward = block.forward

        def checkpointed_forward(*inputs, **kwargs):
            if block.training and torch.is_grad_enabled():
                return checkpoint(
                    original_forward, *inputs, use_reentrant=False,
                    preserve_rng_state=True, **kwargs
                )
            return original_forward(*inputs, **kwargs)

        return checkpointed_forward

    count = 0
    for stack in stacks:
        for block in stack.blocks:
            block.forward = wrap_forward(block)
            count += 1
    if not count:
        raise RuntimeError("No encoder/decoder blocks found to checkpoint.")
    return count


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


# Run a complete first step, including Adam state allocation, at full size.
# Stop on OOM so this experiment never silently becomes patch training.
print("Activation checkpointing: individual encoder and decoder blocks")
print("Model channels:", model_config["num_channels"], "Latent channels:", model_config["latent_channels"])
print("Checking full 208^3 memory with forward/backward/optimizer step...")
training_start_time = time.perf_counter()
autoencoder = AutoencoderKL(**model_config).to(device)
checkpointed_blocks = enable_block_checkpointing(autoencoder)
print("Checkpointed blocks:", checkpointed_blocks)
optimizer = torch.optim.Adam(autoencoder.parameters(), lr=learning_rate)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
autoencoder.train()
torch.cuda.reset_peak_memory_stats()
try:
    first_total, first_reconstruction = train_step(
        autoencoder, optimizer, scaler, patch_size
    )
except torch.cuda.OutOfMemoryError as exc:
    raise RuntimeError(
        "Full 208^3 training ran out of GPU memory even with activation checkpointing. No smaller patch was selected. "
        "Try a smaller model using --channels 16 32 32, which still trains on full 208^3. "
        "This changes model capacity; use a separate output folder for that experiment."
    ) from exc
print("Selected training size:", patch_size, "(full volume)")
print("Peak allocated VRAM (GiB):", round(torch.cuda.max_memory_allocated() / 1024**3, 2))


# ============================================================
# TRAIN ON THE COMPLETE 208^3 SCAN AT EVERY STEP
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
# FULL-VOLUME RECONSTRUCTION (ONE 208^3 WINDOW)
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


print("Reconstructing the full 208^3 volume in one pass...")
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
        "target_size": (208, 208, 208),
        "target_spacing": reference_image.GetSpacing(),
        "training_patch_size": patch_size,
        "model_config": model_config,
        "training_steps": training_steps,
        "training_seconds": training_seconds,
        "learning_rate": learning_rate,
        "kl_weight": 1e-6,
        "activation_checkpointing": "encoder_decoder_blocks; use_reentrant=False; preserve_rng_state=True",
        "optimizer_state_dict": optimizer.state_dict(),
        "amp_scaler_state_dict": scaler.state_dict(),
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "spacing_xyz": reference_image.GetSpacing(),
        "inference": "decode_latent_mean; single full-volume 208^3 pass",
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
