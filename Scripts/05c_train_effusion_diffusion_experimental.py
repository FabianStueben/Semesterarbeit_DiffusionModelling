#!/usr/bin/env python3
# Retained semester thesis implementation. Original file: 8c_train_effusion_conditioned_diffusion.py
"""Train a NEW 2014-2019 anatomy + effusion diffusion model after script 7f.

Keep mask_effusion_conditioning_common.py beside this script. The frozen autoencoder
and original patient split membership are preserved. 7f reuses previous CT
latents and augmentations, and applies those saved transforms to the effusion
mask. Only training patients have augmented views.
Inputs: four noisy CT latent channels + eight CLEAN mask occupancy channels.
Output: four predicted noise channels; masks are never a prediction target.
The masks are concatenated spatial inputs, not cross-attention context.

This retains script 8a's model sizes, EMA, fixed-noise validation, progress
robot, graceful stopping and partial-epoch resume. Start a NEW run; previous
unconditional checkpoints cannot be resumed because input channels differ.
Defaults: epochs=3000, early-stopping patience=30 validation checks, no wall-time limit.
This is a fresh 12-input-channel model; do not resume seven-mask checkpoints.
Effusion can be empty. Conditions remain CLEAN; no condition dropout is added.
Previews use a fixed VALIDATION patient's mask with fixed noise and the EMA
model. They include a mask-conditioned synthetic CT and a full DDIM partial
reconstruction at t=250; neither is a validated anomaly detector.
--check-latents verifies prepared pairs without training; --device cpu is for
small implementation smoke tests. Use CUDA for the real experiment.
Dependencies: same training environment as 8a (torch, monai-generative, numpy,
SimpleITK, rich); no new TotalSegmentator run or autoencoder training.
Settings below are editable; CLI arguments override them.
"""
import argparse
import csv
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
EXPERIMENT = 'combined_mask_effusion_2014_2019_v1'  # Must match script 7f, or override --latent-dir/--output-dir.
LATENT_DIR = PROJECT / 'data/diffusion_inputs' / EXPERIMENT
DEVICE = 'cuda'
from mask_effusion_conditioning_common import (STRUCTURES, GROUPS, read_prepared, load_pair, child, sha)

# ================= USER SETTINGS: EDIT THESE NUMBERS =================
# More channels/blocks give the diffusion model more capacity and use more VRAM.
# Keep THREE levels: the 52^3 latent grid downsamples to 26^3 and 13^3.
MODEL_CHANNELS = (64, 128, 128)      # Previous pilot: (32, 64, 64)
RESIDUAL_BLOCKS = 2                  # Previous pilot: 1
NORM_GROUPS = 8                      # Must divide every channel count.
ATTENTION_LEVELS = (False, False, True)  # Attention only at the small 13^3 grid.
HEAD_CHANNELS = (0, 0, 64)           # At attention levels: positive and divides channels.

EPOCHS = 3000                        # Ceiling, not a required training duration.
BATCH_SIZE = 2                      # If CUDA runs out of memory, try 1 in a NEW run.
LEARNING_RATE = 1e-4                 # 0.0001; increasing it is not necessarily better.
VALIDATE_EVERY = 10
SAMPLE_EVERY = 500                   # 0 disables previews; first/final also preview.
PREVIEW_NOISE_LEVEL = 250             # Partial reconstruction: exact DDIM tail, 251 steps.
SAMPLE_STEPS = 200                   # Generation steps; does not change training loss.
SAVE_EVERY_STEPS = 100
MAX_HOURS = 0                        # No wall-time limit; use --max-hours 96 for a four-day ceiling.
PATIENCE = 30                       # Early stopping after 30 validation checks without sufficient improvement.
MIN_IMPROVEMENT = 1e-4              # Absolute validation MSE change for patience reset.
USE_AUGMENTED_LATENTS = True         # 7f stores original + augmented pairs in one manifest.
EMA_DECAY = 0.999                    # Averaged weights; warmup reduces early lag.
LR_PATIENCE = 8                      # Stalled validation checks before halving LR.
MIN_LEARNING_RATE = 1e-6
DENOISING_DIAGNOSTICS = True         # Fixed validation example; NOT an anomaly map.
SEED = 42
USE_AMP = True                      # Mixed precision saves GPU memory.

# Use a NEW folder for a new architecture/experiment. Existing runs are protected.
RUN = PROJECT / 'data/diffusion_training' / EXPERIMENT
# ================= END USER SETTINGS =================

TIMESTEPS = (50, 250, 500, 750)
VAL_FIELDS = ['val_noise_mse', 'val_t50', 'val_t250', 'val_t500', 'val_t750']
FIELDS = ['epoch', 'steps', 'elapsed_hours', 'learning_rate', 'train_noise_mse',
          *VAL_FIELDS, 'val_x0_raw_mse_t50', 'val_x0_raw_mse_t250',
          'val_x0_raw_mse_t500', 'val_x0_raw_mse_t750']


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
            self.loss_text = f"Noise prediction MSE: {total_loss:.6f}"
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



def atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_export(root):
    return read_prepared(root)


def load_latents(root, manifest, factor, shape):
    cache = {'train': [], 'validation': []}
    total = sum(len(records) for records in manifest['splits'].values())
    count = 0
    for group in GROUPS:
        for record in manifest['splits'][group]:
            path = child(root, record['latent'])
            if sha(path) != record['latent_sha256']:
                raise ValueError(f'Latent/mask pair checksum differs: {path}')
            z, condition = load_pair(path)
            if group != 'test':
                scaled = np.ascontiguousarray(z * np.float32(factor))
                if not np.isfinite(scaled).all(): raise ValueError('Nonfinite scaled latent.')
                cache[group].append((torch.from_numpy(scaled), torch.from_numpy(condition)))
            count += 1
            print(f'\rVerified {count}/{total} latent/mask pairs', end='', flush=True)
    print()
    gib = sum(z.numel()*z.element_size()+c.numel()*c.element_size() for g in cache for z,c in cache[g])/1024**3
    print(f'CPU input cache: {gib:.2f} GiB; masks remain unscaled.', flush=True)
    return cache


def estimate_clean_latent(noisy, noise_prediction, scheduler, level):
    """Analytic x0 estimate for epsilon prediction; no clipping or extra scaling."""
    alpha = scheduler.alphas_cumprod[level].to(device=noisy.device, dtype=torch.float32)
    return (noisy.float() - (1-alpha).sqrt()*noise_prediction.float()) / alpha.sqrt()


def update_ema(ema, model, decay, updates):
    effective_decay = min(decay, (1+updates)/(10+updates))
    with torch.no_grad():
        for target, source in zip(ema.parameters(), model.parameters()):
            target.lerp_(source.detach(), 1-effective_decay)
        for target, source in zip(ema.buffers(), model.buffers()):
            target.copy_(source)


def validation(model, scheduler, latents, seed, use_amp, expired, scale):
    model.eval()
    sums = [0.] * len(TIMESTEPS)
    clean_sums = [0.] * len(TIMESTEPS)
    with torch.inference_mode(), RobotProgress(len(latents) * len(TIMESTEPS), 'Validation') as progress:
        completed = 0
        for i, latent in enumerate(latents):
            z = latent[0][None].to(DEVICE)
            condition = latent[1][None].to(device=DEVICE, dtype=torch.float32)
            for j, level in enumerate(TIMESTEPS):
                if expired():
                    return None
                generator = torch.Generator(device=DEVICE).manual_seed(seed + 10000 + i * 100 + j)
                noise = torch.randn(z.shape, device=DEVICE, generator=generator)
                t = torch.full((1,), level, device=DEVICE, dtype=torch.long)
                noisy = scheduler.add_noise(original_samples=z, noise=noise, timesteps=t)
                with torch.amp.autocast(DEVICE, enabled=use_amp):
                    prediction = model(torch.cat((noisy, condition), dim=1), timesteps=t)
                value = F.mse_loss(prediction.float(), noise.float()).item()
                if not math.isfinite(value):
                    raise RuntimeError('Nonfinite validation noise MSE.')
                sums[j] += value
                clean = estimate_clean_latent(noisy, prediction, scheduler, level)
                clean_value = F.mse_loss(clean/scale, z.float()/scale).item()
                if not math.isfinite(clean_value):
                    raise RuntimeError('Nonfinite validation clean-latent MSE.')
                clean_sums[j] += clean_value
                completed += 1
                progress.update(completed)
    levels = [value / len(latents) for value in sums]
    return [sum(levels) / len(levels), *levels, *[value/len(latents) for value in clean_sums]]


def denoising_diagnostics(model, ae, scheduler, latent, record, scale, epoch, args):
    """Decode one-step x0 estimates of ONE unchanged validation patient's latent.

    High-noise one-step estimates can be poor even for a working model. This is
    NOT a full reverse chain or a validated patient-specific reconstruction.
    Target is the frozen AE reconstruction, not the original CT.
    """
    import SimpleITK as sitk
    folder = args.output_dir / 'denoising_diagnostics' / f'epoch_{epoch:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    ae.to(DEVICE).eval()
    model.eval()
    metrics = []
    def save_volume(values, name):
        if values.shape != (208,208,208) or not np.isfinite(values).all():
            raise RuntimeError('Invalid diagnostic volume.')
        image = sitk.GetImageFromArray(values.astype(np.float32))
        image.SetSpacing(tuple(record['ct_spacing_xyz']))
        image.SetOrigin(tuple(record['ct_origin_xyz']))
        image.SetDirection(tuple(record['ct_direction']))
        sitk.WriteImage(image, str(folder/name), True)
    try:
        with torch.inference_mode():
            z = latent[0][None].to(DEVICE)
            condition = latent[1][None].to(device=DEVICE, dtype=torch.float32)
            with torch.amp.autocast(DEVICE, enabled=not args.fp32):
                target = ae.decode(z/scale)[0,0].float().cpu().numpy()
            save_volume(target, 'target_autoencoder_reconstruction.nii.gz')
            for j, level in enumerate((50,250,750)):
                generator = torch.Generator(device=DEVICE).manual_seed(args.seed+10000+TIMESTEPS.index(level))
                noise = torch.randn(z.shape,device=DEVICE,generator=generator)
                t = torch.full((1,),level,device=DEVICE,dtype=torch.long)
                noisy = scheduler.add_noise(original_samples=z,noise=noise,timesteps=t)
                with torch.amp.autocast(DEVICE,enabled=not args.fp32):
                    prediction = model(torch.cat((noisy, condition), dim=1),timesteps=t)
                clean = estimate_clean_latent(noisy,prediction,scheduler,level)
                with torch.amp.autocast(DEVICE,enabled=not args.fp32):
                    decoded = ae.decode(clean/scale)[0,0].float().cpu().numpy()
                save_volume(decoded,f'one_step_x0_t{level}.nii.gz')
                save_volume(np.abs(decoded-target),f'absolute_error_to_ae_t{level}.nii.gz')
                metrics.append(dict(timestep=level,raw_latent_mse=F.mse_loss(clean/scale,z/scale).item(),
                                    whole_volume_mae_to_ae=float(np.abs(decoded-target).mean())))
        atomic_json(dict(epoch=epoch,patient=record['patient'],weights='EMA',measurements=metrics,
                         note='Fixed-noise ONE-STEP clean-latent estimate. Target is AE reconstruction, '
                              'not original CT. Not a full reverse chain, anomaly map or test evaluation.'),
                    folder/'metrics.json')
    finally:
        ae.to('cpu')
        torch.cuda.empty_cache()


def generate_preview(model, ae, scale, shape, manifest, scheduler_config, epoch, args, expired, prefix='synthetic'):
    """Mask-conditioned generation + exact-tail patient reconstruction.

    Only validation patient 0 is used. Masks stay fixed and clean at every step.
    Dedicated generators isolate preview noise from training RNG state.
    """
    if expired() or args.sample_every == 0: return
    from generative.networks.schedulers import DDIMScheduler
    import SimpleITK as sitk
    record = manifest['splits']['validation'][0]
    raw, labels = load_pair(child(args.latent_dir, record['latent']))
    condition = torch.from_numpy(labels)[None].to(device=DEVICE, dtype=torch.float32)
    z = torch.from_numpy(raw)[None].to(DEVICE) * scale
    ae.to(DEVICE).eval(); model.eval()
    folder = args.output_dir / 'conditional_previews'; folder.mkdir(exist_ok=True)
    stem = f'{prefix}_epoch_{epoch:04d}'
    def write(array, name):
        if array.shape != (208,208,208) or not np.isfinite(array).all():
            raise RuntimeError('Invalid decoded preview.')
        image = sitk.GetImageFromArray(array.astype(np.float32))
        image.SetSpacing(tuple(record['ct_spacing_xyz']))
        image.SetOrigin(tuple(record['ct_origin_xyz']))
        image.SetDirection(tuple(record['ct_direction']))
        sitk.WriteImage(image, str(folder/name), True)
    def decode(value):
        with torch.amp.autocast(DEVICE, enabled=not args.fp32):
            return ae.decode(value/scale)[0,0].float().cpu().numpy()
    try:
        with torch.inference_mode():
            sampler = DDIMScheduler(**scheduler_config)
            sampler.set_timesteps(num_inference_steps=args.sample_steps)
            generator = torch.Generator(device=DEVICE).manual_seed(args.seed+20000)
            sample = torch.randn((1,*shape), device=DEVICE, generator=generator)
            print(f'Generating mask-conditioned preview: {args.sample_steps} DDIM steps...', flush=True)
            for step in sampler.timesteps:
                if expired(): return
                t = torch.full((1,), int(step), device=DEVICE, dtype=torch.long)
                with torch.amp.autocast(DEVICE, enabled=not args.fp32):
                    eps = model(torch.cat((sample, condition), dim=1), timesteps=t)
                sample, _ = sampler.step(eps.float(), int(step), sample, eta=0., generator=generator)
            synthetic = decode(sample)
            write(synthetic, stem+'.nii.gz')
            target = decode(z)
            write(target, stem+'_autoencoder_target.nii.gz')
            # Use the FULL scheduler grid. The tail starts exactly at the noise
            # level used for adding noise; no compressed-grid index mismatch.
            level = args.preview_noise_level
            sampler = DDIMScheduler(**scheduler_config); sampler.set_timesteps(1000)
            generator = torch.Generator(device=DEVICE).manual_seed(args.seed+30000)
            noise = torch.randn(z.shape, device=DEVICE, generator=generator)
            t = torch.full((1,), level, device=DEVICE, dtype=torch.long)
            sample = sampler.add_noise(original_samples=z, noise=noise, timesteps=t)
            for step in range(level, -1, -1):
                if expired(): return
                t = torch.full((1,), step, device=DEVICE, dtype=torch.long)
                with torch.amp.autocast(DEVICE, enabled=not args.fp32):
                    eps = model(torch.cat((sample, condition), dim=1), timesteps=t)
                sample, _ = sampler.step(eps.float(), step, sample, eta=0., generator=generator)
            reconstructed = decode(sample)
            write(reconstructed, stem+f'_reconstruction_t{level}.nii.gz')
            write(np.abs(reconstructed-target), stem+f'_error_to_ae_t{level}.nii.gz')
            atomic_json(dict(epoch=epoch, patient=record['patient'], ct=record['ct'], data_root=manifest['data_root'],
                structures=list(STRUCTURES), weights='EMA', scale_factor=scale,
                synthetic_sampling_steps=args.sample_steps, synthetic_seed=args.seed+20000,
                reconstruction_start_timestep=level, reconstruction_sampling_steps=level+1,
                reconstruction_seed=args.seed+30000, sampler='DDIM, eta=0, no latent clipping',
                whole_volume_mae_to_ae=float(np.abs(reconstructed-target).mean()),
                autoencoder_sha256=manifest['checkpoint_sha256'],
                note='Validation-only previews with fixed anatomical conditioning. Error is relative to AE output, '
                     'not the original CT. No lesion labels, thresholds, or detection accuracy are measured.'), folder/(stem+'.json'))
            print(f'Preview: {folder/(stem+".nii.gz")}', flush=True)
    finally:
        ae.to('cpu')
        if DEVICE == 'cuda': torch.cuda.empty_cache()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--latent-dir', type=Path, default=LATENT_DIR)
    parser.add_argument('--output-dir', type=Path, default=RUN)
    parser.add_argument('--autoencoder', type=Path, help='Default: checkpoint recorded in latent manifest.')
    parser.add_argument('--channels', type=int, nargs=3, default=MODEL_CHANNELS, help='Channel counts at the three UNet levels.')
    parser.add_argument('--res-blocks', type=int, default=RESIDUAL_BLOCKS)
    parser.add_argument('--norm-groups', type=int, default=NORM_GROUPS)
    parser.add_argument('--head-channels', type=int, nargs=3, default=HEAD_CHANNELS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE)
    parser.add_argument('--val-every', type=int, default=VALIDATE_EVERY)
    parser.add_argument('--sample-every', type=int, default=SAMPLE_EVERY, help='0 disables synthetic previews.')
    parser.add_argument('--preview-noise-level', type=int, default=PREVIEW_NOISE_LEVEL)
    parser.add_argument('--sample-steps', type=int, default=SAMPLE_STEPS, help='DDIM sampling steps, 1 to 1000.')
    parser.add_argument('--save-every-steps', type=int, default=SAVE_EVERY_STEPS)
    parser.add_argument('--max-hours', type=float, default=MAX_HOURS, help='Budget per invocation; 0 disables. Current batch or preview may finish after it.')
    parser.add_argument('--patience', type=int, default=PATIENCE, help='Validation checks without improvement; 0 disables.')
    parser.add_argument('--min-improvement', type=float, default=MIN_IMPROVEMENT)
    parser.add_argument('--ema-decay', type=float, default=EMA_DECAY)
    parser.add_argument('--lr-patience', type=int, default=LR_PATIENCE)
    parser.add_argument('--min-learning-rate', type=float, default=MIN_LEARNING_RATE)
    parser.add_argument('--no-augmentation', dest='use_augmentation', action='store_false', default=USE_AUGMENTED_LATENTS)
    parser.add_argument('--no-diagnostics', dest='diagnostics', action='store_false', default=DENOISING_DIAGNOSTICS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fp32', action='store_true', default=not USE_AMP)
    parser.add_argument('--check-latents', action='store_true')
    parser.add_argument('--demo-mascot', action='store_true')
    args = parser.parse_args(argv)
    if (not math.isfinite(args.ema_decay) or not 0 <= args.ema_decay < 1
            or args.lr_patience < 0 or not math.isfinite(args.min_improvement) or args.min_improvement < 0
            or not math.isfinite(args.min_learning_rate) or not 0 < args.min_learning_rate <= args.learning_rate):
        parser.error('Invalid EMA decay, LR patience, minimum LR or minimum improvement.')
    args.fp32 = args.fp32 or args.device == 'cpu'
    if args.threads < 1: parser.error('Threads must be positive.')
    args.channels = tuple(args.channels)
    args.head_channels = tuple(args.head_channels)
    if len(args.channels) != 3 or len(args.head_channels) != 3 or len(ATTENTION_LEVELS) != 3:
        parser.error('Channels, attention levels and head channels must each have three entries.')
    if args.res_blocks < 1 or args.norm_groups < 1 or any(c < 1 or c % args.norm_groups for c in args.channels):
        parser.error('Residual blocks/groups must be positive; groups must divide every channel count.')
    if any(not isinstance(enabled, bool) for enabled in ATTENTION_LEVELS):
        parser.error('Attention levels must contain True/False values.')
    for channels, enabled, heads in zip(args.channels, ATTENTION_LEVELS, args.head_channels):
        if heads < 0 or (enabled and (heads == 0 or channels % heads)):
            parser.error('At each attention level, head channels must be positive and divide channels.')
    if min(args.epochs, args.batch_size, args.val_every, args.save_every_steps) < 1:
        parser.error('Epochs, batch size, validation and save intervals must be positive.')
    if not 1 <= args.sample_steps <= 1000 or not 0 <= args.preview_noise_level < 1000 or min(args.sample_every, args.patience) < 0:
        parser.error('Invalid sampling or early-stopping setting.')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.max_hours) or args.max_hours < 0:
        parser.error('Learning rate must be positive; max-hours must be nonnegative and finite.')
    args.latent_dir = args.latent_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    started = time.perf_counter()
    global np, torch, F, Console, Group, Live, Progress, DEVICE
    global TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn, Table, Text
    DEVICE = args.device
    from rich.console import Console, Group
    from rich.live import Live
    from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.table import Table
    from rich.text import Text
    if args.demo_mascot:
        with RobotProgress(60, 'Robot preview') as progress:
            for i in range(60):
                time.sleep(.1)
                progress.update(i + 1)
        return 0
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(args.threads)
    manifest, scaling, scale, shape, signature = read_export(args.latent_dir)
    original_train_count = sum(r['variant']==0 for r in manifest['splits']['train'])
    augmentation_signature = signature if args.use_augmentation else None
    if not args.use_augmentation:
        manifest['splits']['train'] = [r for r in manifest['splits']['train'] if r['variant']==0]
    for group in ('train', 'validation', 'test'):
        print(f'{group}: {len(manifest["splits"][group])} latents')
    print(f'Latent grid [C,Z,Y,X]: {shape}; scale factor: {scale:.6f}', flush=True)
    print(f'Training: {original_train_count} originals + '
          f'{len(manifest["splits"]["train"])-original_train_count} augmentations; '
          f'{len({r["patient"] for r in manifest["splits"]["train"]})} independent patients.',flush=True)
    latents = load_latents(args.latent_dir, manifest, scale, shape)
    if args.check_latents:
        print('All latent files and splits passed. No training or output files created.')
        return 0
    if DEVICE == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Activate the CUDA training environment.')
    if not args.resume and args.output_dir.exists() and any(p.name != '.training.lock' for p in args.output_dir.iterdir()):
        raise ValueError('Output folder is not empty. Use --resume or a new --output-dir.')
    # Prevent two terminal launches writing to the same checkpoint directory.
    import fcntl
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_lock = (args.output_dir/'.training.lock').open('a')
    try: fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        training_lock.close()
        raise RuntimeError('Another training process is using this output directory.')
    try:
        from generative.networks.nets import DiffusionModelUNet, AutoencoderKL
        from generative.networks.schedulers import DDPMScheduler
        model_config = dict(spatial_dims=3, in_channels=shape[0]+len(STRUCTURES), out_channels=shape[0], num_res_blocks=args.res_blocks,
                            num_channels=args.channels, norm_num_groups=args.norm_groups,
                            attention_levels=ATTENTION_LEVELS, num_head_channels=args.head_channels,
                            with_conditioning=False)
        scheduler_config = dict(num_train_timesteps=1000, schedule='scaled_linear_beta',
                                beta_start=.0015, beta_end=.0195, clip_sample=False, prediction_type='epsilon')
        core = dict(model_config=model_config, scheduler_config=scheduler_config,
                    batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed,
                    amp=not args.fp32, device=DEVICE, scale_factor=scale, validation_timesteps=TIMESTEPS,
                    validation='Fixed seeded Gaussian noise at four levels; equally weighted scan/level MSE',
                    gradient_clip_norm=1., latent_export_signature=signature,
                    format_version=4, augmentation_signature=augmentation_signature,
                    conditioning=dict(method='channel_concatenation', structures=list(STRUCTURES),
                                      mask_pooling=manifest['mask_pooling'], masks_noised=False, masks_scaled=False),
                    ema_decay=args.ema_decay, validation_weights='EMA',
                    lr_scheduler=dict(name='ReduceLROnPlateau',factor=.5,patience=args.lr_patience,
                                      min_lr=args.min_learning_rate,threshold=args.min_improvement,threshold_mode='abs'),
                    early_stopping=dict(patience=args.patience,min_improvement=args.min_improvement),
                    validation_every=args.val_every)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        shuffle_rng = random.Random(args.seed)
        model = DiffusionModelUNet(**model_config).to(DEVICE)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        print(f'Inputs: 4 CT latent + {len(STRUCTURES)} mask channels; model channels: {args.channels}; residual blocks: {args.res_blocks}; '
              f'parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
        scheduler = DDPMScheduler(**scheduler_config)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,
                        patience=args.lr_patience,min_lr=args.min_learning_rate,
                        threshold=args.min_improvement,threshold_mode='abs')
        scaler = torch.amp.GradScaler(DEVICE, enabled=not args.fp32)
        ae = None
        if args.sample_every:
            ae_path = (args.autoencoder or Path(manifest['checkpoint'])).expanduser().resolve()
            if hashlib.sha256(ae_path.read_bytes()).hexdigest() != manifest['checkpoint_sha256']:
                raise ValueError('Decoder checkpoint does not match the autoencoder used to export these latents.')
            saved_ae = torch.load(ae_path, map_location='cpu', weights_only=False)
            # Initializing a decoder for previews must not change training noise RNG.
            with torch.random.fork_rng(devices=[]):
                ae = AutoencoderKL(**saved_ae['model_config'])
            ae.load_state_dict(saved_ae['model_state_dict'], strict=True)
            ae.eval().requires_grad_(False)  # CPU until a preview is requested.
            del saved_ae
        state = dict(epoch=1, cursor=0, order=None, loss_sum=0., steps=0, completed_epochs=0,
                     best_score=float('inf'), best_epoch=None, bad_validations=0,
                     stopping_score=float('inf'), optimizer_updates=0, skipped_amp_updates=0)
        prior_seconds = 0.
        if args.resume:
            saved = torch.load(args.output_dir / 'last.pt', map_location='cpu', weights_only=False)
            if saved['core_config'] != core:
                raise ValueError('Resume configuration/version differs. This mask-conditioned version needs a fresh run; '
                                 'resume only its own checkpoints with unchanged training settings.')
            model.load_state_dict(saved['raw_model_state_dict'], strict=True)
            ema.load_state_dict(saved['model_state_dict'], strict=True)
            optimizer.load_state_dict(saved['optimizer_state_dict']); scaler.load_state_dict(saved['amp_scaler_state_dict'])
            lr_scheduler.load_state_dict(saved['lr_scheduler_state_dict'])
            state = saved['training_state']; shuffle_rng.setstate(saved['shuffle_rng_state'])
            torch.set_rng_state(saved['torch_rng_state']); torch.cuda.set_rng_state_all(saved['cuda_rng_state']) if DEVICE == 'cuda' else None
            prior_seconds = saved['elapsed_seconds']
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(dict(**core, epochs=args.epochs, sample_every=args.sample_every,
                         sample_steps=args.sample_steps, max_hours=args.max_hours, patience=args.patience,
                         latent_dir=str(args.latent_dir), frozen_autoencoder=manifest['checkpoint'],
                         original_training_scans=original_train_count,
                         augmented_training_scans=len(manifest['splits']['train'])-original_train_count,
                         denoising_diagnostics=args.diagnostics,
                         checkpoint_sha256=manifest['checkpoint_sha256'], pilot='2014-2019 eight-mask-conditioned latent diffusion including effusion'),
                    args.output_dir / 'run_config.json')
        atomic_json(manifest['splits'], args.output_dir / 'splits.json')
        metrics_file = args.output_dir / 'metrics.csv'
        if args.resume and metrics_file.exists():
            # If interrupted between appending a row and saving last.pt, discard
            # rows beyond the checkpoint rather than duplicating an epoch on resume.
            with metrics_file.open(newline='') as handle:
                rows = {int(r['epoch']):r for r in csv.DictReader(handle)
                        if int(r['epoch']) <= state['completed_epochs']}
            temp = metrics_file.with_suffix('.csv.tmp')
            with temp.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS); writer.writeheader()
                writer.writerows(rows[k] for k in sorted(rows))
            temp.replace(metrics_file)
        if not metrics_file.exists():
            with metrics_file.open('w', newline='') as handle:
                csv.DictWriter(handle, fieldnames=FIELDS).writeheader()
        stop_requested = False

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGINT, request_stop); signal.signal(signal.SIGTERM, request_stop)

        def expired():
            return stop_requested or bool(args.max_hours and time.perf_counter()-started >= args.max_hours*3600)

        def save(path):
            atomic_save(dict(model_state_dict=ema.state_dict(), raw_model_state_dict=model.state_dict(),
                             weights_for_inference='EMA', lr_scheduler_state_dict=lr_scheduler.state_dict(),
                             optimizer_state_dict=optimizer.state_dict(),
                             amp_scaler_state_dict=scaler.state_dict(), training_state=state, core_config=core,
                             autoencoder_checkpoint=manifest['checkpoint'], autoencoder_sha256=manifest['checkpoint_sha256'],
                             scale_factor=scale, latent_shape=shape, model_config=model_config, scheduler_config=scheduler_config,
                             structures=list(STRUCTURES), mask_pooling=manifest['mask_pooling'], conditioning_method='channel_concatenation',
                             splits=manifest['splits'], elapsed_seconds=prior_seconds+time.perf_counter()-started,
                             shuffle_rng_state=shuffle_rng.getstate(), torch_rng_state=torch.get_rng_state(),
                             cuda_rng_state=torch.cuda.get_rng_state_all(), torch_version=str(torch.__version__)), path)

        n_train = len(latents['train'])
        batches = math.ceil(n_train / args.batch_size)
        if DEVICE == 'cuda':
            print(f'GPU: {torch.cuda.get_device_name(0)}; free VRAM: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB')
        else: print('Device: CPU (implementation smoke tests only).')
        print(f'Batch {args.batch_size}; {batches} steps/epoch; {args.epochs} epochs; start epoch {state["epoch"]}.', flush=True)
        if DEVICE == 'cuda': torch.cuda.reset_peak_memory_stats()
        reason = 'epoch limit reached'
        try:
            while state['epoch'] <= args.epochs:
                if expired():
                    reason = 'stop requested' if stop_requested else 'time budget reached'; break
                epoch = state['epoch']
                if state['order'] is None:
                    state['order'] = list(range(n_train)); shuffle_rng.shuffle(state['order'])
                model.train()
                with RobotProgress(batches, f'Diffusion epoch {epoch}/{args.epochs}') as progress:
                    progress.update(math.ceil(state['cursor']/args.batch_size))
                    while state['cursor'] < n_train and not expired():
                        indices = state['order'][state['cursor']:state['cursor']+args.batch_size]
                        z = torch.stack([latents['train'][i][0] for i in indices]).to(DEVICE)
                        condition = torch.stack([latents['train'][i][1] for i in indices]).to(device=DEVICE, dtype=torch.float32)
                        noise = torch.randn_like(z)
                        t = torch.randint(0, 1000, (len(indices),), device=DEVICE, dtype=torch.long)
                        noisy = scheduler.add_noise(original_samples=z, noise=noise, timesteps=t)
                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast(DEVICE, enabled=not args.fp32):
                            prediction = model(torch.cat((noisy, condition), dim=1), timesteps=t)
                        loss = F.mse_loss(prediction.float(), noise.float())
                        if not torch.isfinite(loss).item():
                            raise RuntimeError('Nonfinite diffusion training loss.')
                        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer); scaler.update()
                        if scaler.get_scale() >= previous_scale:
                            state['optimizer_updates'] += 1
                            update_ema(ema,model,args.ema_decay,state['optimizer_updates'])
                        else:
                            state['skipped_amp_updates'] += 1
                        value = loss.item()
                        state['loss_sum'] += value * len(indices)
                        state['cursor'] += len(indices); state['steps'] += 1
                        optimizer.zero_grad(set_to_none=True)
                        progress.update(math.ceil(state['cursor']/args.batch_size), value, value)
                        if state['steps'] % args.save_every_steps == 0:
                            save(args.output_dir / 'last.pt')
                        del z, condition, noisy, noise, prediction, loss
                if state['cursor'] != n_train:
                    reason = 'stop requested' if stop_requested else 'time budget reached'; break
                train_mean = state['loss_sum'] / n_train
                state.update(epoch=epoch+1, completed_epochs=epoch, cursor=0, order=None, loss_sum=0.)
                val = None
                if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
                    val = validation(ema, scheduler, latents['validation'], args.seed, not args.fp32, expired, scale)
                    if val is not None:
                        lr_scheduler.step(val[0])
                        if val[0] < state['stopping_score']-args.min_improvement:
                            state.update(stopping_score=val[0],bad_validations=0)
                        else:
                            state['bad_validations'] += 1
                        if val[0] < state['best_score']:
                            state.update(best_score=val[0], best_epoch=epoch)
                            save(args.output_dir / 'best.pt')
                row = dict(epoch=epoch, steps=state['steps'], elapsed_hours=(prior_seconds+time.perf_counter()-started)/3600,
                           learning_rate=optimizer.param_groups[0]['lr'], train_noise_mse=train_mean)
                if val is not None:
                    row.update(zip([*VAL_FIELDS,*[f'val_x0_raw_mse_t{t}' for t in TIMESTEPS]], val))
                with metrics_file.open('a', newline='') as handle:
                    csv.DictWriter(handle, fieldnames=FIELDS).writerow(row)
                save(args.output_dir / 'last.pt')
                print(f'Epoch {epoch}: noise MSE={train_mean:.6f}' +
                      (f'; EMA validation={val[0]:.6f}' if val is not None else '') +
                      f'; LR={optimizer.param_groups[0]["lr"]:.2g}; '
                      f'best epoch={state["best_epoch"]}', flush=True)
                if ae is not None and (epoch == 1 or epoch % args.sample_every == 0 or epoch == args.epochs):
                    generate_preview(ema, ae, scale, shape, manifest, scheduler_config, epoch, args, expired)
                    if args.diagnostics and not expired():
                        denoising_diagnostics(ema,ae,scheduler,latents['validation'][0],
                                              manifest['splits']['validation'][0],scale,epoch,args)
                if args.patience and state['bad_validations'] >= args.patience:
                    reason = 'early stopping'; break
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            optimizer.zero_grad(set_to_none=True)
            save(args.output_dir/'last.pt')
            atomic_json(dict(reason='CUDA out of memory', completed_epochs=state['completed_epochs'],
                             steps=state['steps'], best_epoch=state['best_epoch']), args.output_dir/'summary.json')
            raise RuntimeError('CUDA out of memory. Start a fresh --output-dir with --batch-size 1. '
                               'If OOM happens only during previews, use --sample-every 0 and sample separately later.') from exc
        except Exception as exc:
            optimizer.zero_grad(set_to_none=True)
            save(args.output_dir/'last.pt')
            atomic_json(dict(reason='failed', error=f'{type(exc).__name__}: {exc}',
                             completed_epochs=state['completed_epochs'], steps=state['steps']), args.output_dir/'summary.json')
            raise
        optimizer.zero_grad(set_to_none=True)
        save(args.output_dir / 'last.pt')
        # Save one explicitly named best-model preview after normal/early completion.
        # last.pt above retains the actual final EMA/raw states for exact resume.
        if ae is not None and state['best_epoch'] is not None and not expired():
            best = torch.load(args.output_dir/'best.pt',map_location='cpu',weights_only=False)
            ema.load_state_dict(best['model_state_dict'],strict=True)
            del best
            generate_preview(ema,ae,scale,shape,manifest,scheduler_config,state['best_epoch'],args,expired,prefix='best')
        summary = dict(reason=reason, completed_epochs=state['completed_epochs'], steps=state['steps'],
                       best_epoch=state['best_epoch'], best_validation_noise_mse=state['best_score'] if math.isfinite(state['best_score']) else None,
                       runtime_hours=(time.perf_counter()-started)/3600, total_hours=(prior_seconds+time.perf_counter()-started)/3600,
                       peak_allocated_vram_gib=(torch.cuda.max_memory_allocated()/1024**3 if DEVICE == 'cuda' else 0.),
                       inference_weights='EMA', original_training_scans=original_train_count,
                       augmented_training_scans=n_train-original_train_count,
                       optimizer_updates=state['optimizer_updates'],skipped_amp_updates=state['skipped_amp_updates'],
                       test_set_evaluated=False, patient_specific_reconstruction_implemented=True, anomaly_detection_validated=False)
        atomic_json(summary, args.output_dir / 'summary.json')
        print(f'Finished: {reason}; {state["completed_epochs"]} epochs / {state["steps"]} steps; '
              f'best epoch {state["best_epoch"]}; runtime {summary["runtime_hours"]:.2f} h.\nOutputs: {args.output_dir}')
        return 0

    finally:
        fcntl.flock(training_lock, fcntl.LOCK_UN)
        training_lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
