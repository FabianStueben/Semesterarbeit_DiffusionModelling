#!/usr/bin/env python3
"""Full-volume multi-patient AutoencoderKL pilot: 1000 epochs, 208^3, 1 mm.

Run: python -u Scripts/5_train_autoencoder_healthy.py
Resume: python -u Scripts/5_train_autoencoder_healthy.py --resume
Dependencies: torch (CUDA), monai-generative, numpy, SimpleITK, rich.
Inputs: Healthy_Prepared/**/CT_*_masked_normalized.nii.gz and matching
pericardium_*.nii.gz masks. Checks every pair before training. The HU crops are
retained for inspection but are NOT inputs to this trainer.

Added for this pilot:
- Seeded patient-level 80/10/10 split (52/7/6 for 65 patients), saved in splits.json.
- One full-volume scan per optimizer step; shuffle once per epoch.
- Block activation checkpointing, CUDA float16 AMP, attention disabled.
- Loss = pericardium MAE + 0.05 * outside-mask MAE + 0.001 * mean KL.
  These are pilot weights; KL uses a mean rather than the old summed reduction.
- Validation in epoch 1, then every 5 epochs, and at the final epoch.
- Deterministic validation reconstructions from the latent mean; raw-output
  cardiac MAE selects best.pt. Regional RMSE/background/whole-volume MAE logged.
- last.pt every 100 steps and each epoch; best.pt after validation improvements.
- Resume weights, optimizer, AMP scaler, RNG, shuffle order and partial-epoch
  cursor. Dataset/model/loss settings must match. No one-scan weights are loaded.
- metrics.csv, run_config.json, summary.json, latest/best validation NIfTIs.
- Blue pixel robot, elapsed/remaining time, graceful Ctrl+C / SIGTERM handling.
- 24-hour budget checked between scans. Current scan and final save may extend
  past it. Early stopping is optional (--patience); disabled by default.
- Held-out test patients never used for fitting or checkpoint selection.

Data check: python Scripts/5_train_autoencoder_healthy.py --check-data
One-epoch test: python -u Scripts/5_train_autoencoder_healthy.py --epochs 1
               --output-dir data/autoencoder_training/healthy_smoke
Overnight: python -u Scripts/5_train_autoencoder_healthy.py --epochs 1000
Resume: python -u Scripts/5_train_autoencoder_healthy.py --resume
If your working one-scan configuration used smaller channels, use the same
--channels 16 32 32 for both the initial run and its resumes.
"""
import argparse
from collections import OrderedDict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import time

PROJECT = Path('/home/fabianst/Documents/Semesterarbeit_DiffusionModelling')
SIZE = (208, 208, 208)
SPACING = (1., 1., 1.)
LOG_FIELDS = ['epoch', 'steps', 'elapsed_hours', 'train_total', 'train_foreground_mae',
              'train_background_mae', 'train_kl_mean', 'val_foreground_mae',
              'val_foreground_rmse', 'val_background_mae', 'val_whole_mae']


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


def discover(root):
    records = []
    files = sorted(root.rglob('CT_*_masked_normalized.nii.gz'))
    if not files:
        raise ValueError(f'No prepared normalized CTs found under {root}')
    for ct in files:
        base = ct.name[len('CT_'):-len('_masked_normalized.nii.gz')]
        mask = ct.with_name(f'pericardium_{base}.nii.gz')
        if not mask.is_file():
            raise ValueError(f'Missing matching mask: {mask}')
        patient_match = re.search(r'IRM[_-](\d{2})[-_](\d{4})(?!\d)', base, re.I)
        if not patient_match:
            raise ValueError(f'Cannot resolve patient ID in {ct.name}')
        patient = f'IRM_{patient_match[1]}-{patient_match[2]}'
        records.append(dict(patient=patient, ct=str(ct.relative_to(root)), mask=str(mask.relative_to(root)),
                            ct_size=ct.stat().st_size, mask_size=mask.stat().st_size,
                            ct_mtime_ns=ct.stat().st_mtime_ns, mask_mtime_ns=mask.stat().st_mtime_ns))
    return records


def make_splits(records, seed):
    patients = sorted({r['patient'] for r in records})
    if len(patients) < 10:
        raise ValueError('At least 10 distinct patients required for this three-way pilot split.')
    random.Random(seed).shuffle(patients)
    n_val = max(1, int(len(patients) * .1 + .5))
    n_test = max(1, int(len(patients) * .1))
    groups = {'validation': set(patients[:n_val]), 'test': set(patients[n_val:n_val+n_test]),
              'train': set(patients[n_val+n_test:])}
    return {group: [r for r in records if r['patient'] in ids] for group, ids in groups.items()}


def geometry_equal(a, b):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-5)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=1e-5))


class PreparedScans:
    def __init__(self, root, cache_scans=0):
        self.root, self.cache_scans, self.cache = root, cache_scans, OrderedDict()

    def load(self, record):
        key = record['ct']
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        ct = sitk.ReadImage(str(self.root / record['ct']))
        mask = sitk.ReadImage(str(self.root / record['mask']))
        if any(im.GetDimension() != 3 or im.GetNumberOfComponentsPerPixel() != 1 for im in (ct, mask)):
            raise ValueError(f'{key}: expected scalar 3D CT and mask.')
        if ct.GetSize() != SIZE or not np.allclose(ct.GetSpacing(), SPACING, rtol=0, atol=1e-5):
            raise ValueError(f'{key}: expected 208^3 at 1 mm, got {ct.GetSize()}, {ct.GetSpacing()}')
        if not geometry_equal(ct, mask):
            raise ValueError(f'{key}: CT and mask grids do not match.')
        array = sitk.GetArrayFromImage(ct).astype(np.float32)
        labels = sitk.GetArrayFromImage(mask)
        if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
            raise ValueError(f'{key}: CT must contain finite normalized values in [0, 1].')
        if not np.isin(labels, (0, 1)).all() or not np.any(labels):
            raise ValueError(f'{key}: mask must be nonempty and binary 0/1.')
        result = (np.ascontiguousarray(array), np.ascontiguousarray(labels.astype(np.uint8)))
        if self.cache_scans:
            self.cache[key] = result
            while len(self.cache) > self.cache_scans:
                self.cache.popitem(last=False)
        return result

    def tensors(self, record, device):
        array, labels = self.load(record)
        return (torch.from_numpy(array)[None, None].to(device),
                torch.from_numpy(labels)[None, None].to(device, dtype=torch.float32))


def regional_losses(reconstruction, target, mask):
    difference = (reconstruction.float() - target).abs()
    foreground = (difference * mask).sum() / mask.sum().clamp_min(1)
    background = (difference * (1 - mask)).sum() / (1 - mask).sum().clamp_min(1)
    return foreground, background


def mean_kl(mu, sigma):
    variance = sigma.float().square().clamp_min(1e-8)
    # Mean per latent element: independent of grid size and channel count.
    return .5 * (mu.float().square() + variance - variance.log() - 1).mean()


def training_step(model, optimizer, scaler, scans, record, device, args):
    x, mask = scans.tensors(record, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        reconstruction, mu, sigma = model(x)
    fg, bg = regional_losses(reconstruction, x, mask)
    kl = mean_kl(mu, sigma)
    loss = fg + args.background_weight * bg + args.kl_weight * kl
    if not torch.isfinite(loss).item():
        raise RuntimeError(f'Nonfinite loss on {record["ct"]}')
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    values = [loss.item(), fg.item(), bg.item(), kl.item()]
    optimizer.zero_grad(set_to_none=True)
    return values


def write_nifti(array, reference, path):
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path), True)


def validate(model, scans, records, device, expired, preview_count):
    model.eval()
    metrics, previews = [], []
    with torch.no_grad(), RobotProgress(len(records), 'Validation') as progress:
        for index, record in enumerate(records):
            if expired():
                return None, []  # Never rank checkpoints on a partial validation set.
            x, mask = scans.tensors(record, device)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                mu, _ = model.encode(x)
                reconstruction = model.decode(mu)  # deterministic latent mean
            fg, bg = regional_losses(reconstruction, x, mask)
            difference = reconstruction.float() - x
            rmse = ((difference.square() * mask).sum() / mask.sum()).sqrt()
            whole = difference.abs().mean()
            values = [fg.item(), rmse.item(), bg.item(), whole.item()]
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError(f'Nonfinite validation metric on {record["ct"]}')
            metrics.append(values)
            if index < preview_count:
                previews.append((record, reconstruction[0, 0].float().cpu().numpy(),
                                 difference[0, 0].abs().cpu().numpy()))
            progress.update(index + 1)
    return np.asarray(metrics).mean(axis=0).tolist(), previews


def export_previews(previews, scans, folder, epoch):
    folder.mkdir(parents=True, exist_ok=True)
    for record, reconstruction, error in previews:
        reference = sitk.ReadImage(str(scans.root / record['ct']))
        # Filenames distinguish multiple series from the same patient.
        stem = Path(record['ct']).name[:-len('.nii.gz')]
        write_nifti(reconstruction, reference, folder / f'{stem}_reconstruction.nii.gz')
        write_nifti(error, reference, folder / f'{stem}_error.nii.gz')
    (folder / 'epoch.json').write_text(json.dumps({'epoch': epoch, 'inputs': [r[0]['ct'] for r in previews]}, indent=2))


def atomic_torch_save(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=PROJECT / 'Healthy_Prepared')
    parser.add_argument('--output-dir', type=Path, default=PROJECT / 'data/autoencoder_training/healthy_1000epochs')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--channels', type=int, nargs=3, default=(32, 64, 64))
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--kl-weight', type=float, default=1e-3,
                        help='Weight of mean KL per latent element; not comparable to the old summed KL coefficient.')
    parser.add_argument('--background-weight', type=float, default=.05)
    parser.add_argument('--val-every', type=int, default=5)
    parser.add_argument('--save-every-steps', type=int, default=100)
    parser.add_argument('--preview-count', type=int, default=3)
    parser.add_argument('--max-hours', type=float, default=24, help='Per-invocation time budget; 0 disables. Checked between scans.')
    parser.add_argument('--patience', type=int, default=0, help='Validation checks without improvement before early stop; 0 disables for pilot.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cache-scans', type=int, default=0, help='Number of scans cached in CPU RAM; default loads one at a time.')
    parser.add_argument('--resume', nargs='?', const='last.pt', help='Resume this output folder or specify an explicit trusted local checkpoint.')
    parser.add_argument('--check-data', action='store_true', help='Validate all CT/mask files and print split counts; do not train.')
    parser.add_argument('--demo-mascot', action='store_true')
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.val_every < 1 or args.save_every_steps < 1:
        parser.error('Epochs and validation/save intervals must be positive.')
    if any(c < 8 or c % 8 for c in args.channels):
        parser.error('Channel counts must be positive multiples of 8.')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if any(not math.isfinite(v) or v < 0 for v in (args.kl_weight, args.background_weight, args.max_hours)):
        parser.error('Loss weights and max-hours must be finite and nonnegative.')
    if min(args.preview_count, args.patience, args.cache_scans) < 0:
        parser.error('Preview count, patience and cache size must be nonnegative.')
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv=None):
    args = arguments(argv)
    started = time.perf_counter()
    global np, sitk, torch, checkpoint, AutoencoderKL, Console, Group, Live, Progress
    global TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn, Table, Text
    from rich.console import Console, Group
    from rich.live import Live
    from rich.progress import (Progress, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn)
    from rich.table import Table
    from rich.text import Text
    if args.demo_mascot:
        with RobotProgress(60, 'Robot preview') as progress:
            for i in range(60):
                time.sleep(.1)
                progress.update(i + 1)
        return 0
    import numpy as np
    import SimpleITK as sitk
    records = discover(args.data_dir)
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    split_file = args.output_dir / 'splits.json'
    if args.resume:
        if not split_file.is_file():
            raise ValueError('Resume requires the original output folder containing splits.json.')
        manifest = json.loads(split_file.read_text())
        if manifest['fingerprint'] != fingerprint:
            raise ValueError('Prepared dataset changed since the saved run. Use a new output folder.')
        splits = manifest['splits']
    else:
        splits = make_splits(records, args.seed)
        manifest = dict(fingerprint=fingerprint, seed=args.seed, splits=splits)
    for name, group in splits.items():
        print(f'{name}: {len(group)} scans / {len({r["patient"] for r in group})} patients', flush=True)
    scans = PreparedScans(args.data_dir, args.cache_scans)
    print('Checking all CT/mask grids, intensities and masks...', flush=True)
    for i, record in enumerate(records, 1):
        scans.load(record)
        print(f'\rChecked {i}/{len(records)}', end='', flush=True)
    print()
    if args.check_data:
        print('All prepared pairs passed. No training or output files created.')
        return 0
    import torch
    from torch.utils.checkpoint import checkpoint
    from generative.networks.nets import AutoencoderKL
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Select your CUDA-enabled training environment.')
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Output folder is not empty. Use --resume or select a new --output-dir.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        split_file.write_text(json.dumps(manifest, indent=2))
    config = dict(spatial_dims=3, in_channels=1, out_channels=1, num_channels=tuple(args.channels),
                  latent_channels=4, num_res_blocks=1, norm_num_groups=8,
                  attention_levels=(False, False, False), with_encoder_nonlocal_attn=False,
                  with_decoder_nonlocal_attn=False)
    objective = dict(kl_weight=args.kl_weight, background_weight=args.background_weight,
                     learning_rate=args.learning_rate, kl_reduction='mean_per_latent_element')
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    shuffle_rng = random.Random(args.seed)
    model = AutoencoderKL(**config).to(device)
    print('Checkpointed blocks:', enable_block_checkpointing(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    state = dict(epoch=1, cursor=0, order=None, sums=[0.] * 4, steps=0,
                 best_score=float('inf'), best_epoch=None, bad_validations=0, completed_epochs=0)
    prior_seconds = 0.
    if args.resume:
        resume_path = (args.output_dir / 'last.pt') if args.resume == 'last.pt' else Path(args.resume).expanduser().resolve()
        # These are full checkpoints created by this script, not third-party weights.
        saved = torch.load(resume_path, map_location='cpu', weights_only=False)
        if saved['dataset_fingerprint'] != fingerprint or saved['model_config'] != config or saved['objective'] != objective:
            raise ValueError('Resume dataset, model channels, learning rate or loss settings differ from the checkpoint.')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scaler.load_state_dict(saved['amp_scaler_state_dict'])
        state = saved['training_state']
        shuffle_rng.setstate(saved['shuffle_rng_state'])
        torch.set_rng_state(saved['torch_rng_state'])
        torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
        prior_seconds = saved['elapsed_seconds']
    run_config = dict(model_config=config, objective=objective, epochs=args.epochs, batch_size=1,
                      training_size=SIZE, spacing=SPACING, validation_interval=args.val_every,
                      max_hours=args.max_hours, early_stopping_patience=args.patience,
                      activation_checkpointing='encoder_decoder_blocks; use_reentrant=False',
                      validation_inference='decode_latent_mean; raw outputs; macro-average across scans')
    (args.output_dir / 'run_config.json').write_text(json.dumps(run_config, indent=2))
    log = args.output_dir / 'metrics.csv'
    if not log.exists():
        with log.open('w', newline='') as handle:
            csv.DictWriter(handle, fieldnames=LOG_FIELDS).writeheader()
    print(f'GPU: {torch.cuda.get_device_name(0)}; free VRAM: {torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB')
    torch.cuda.reset_peak_memory_stats()
    print(f'Full 208^3; batch 1; {args.epochs} epochs; '
          f'{len(splits["train"]) * args.epochs:,} target steps; starting at epoch {state["epoch"]}.', flush=True)

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            print('\nStop requested; finishing the current scan and saving...', flush=True)
        stop_requested = True

    # Finish a complete optimizer step before saving, rather than interrupting
    # an in-progress weight update. Hard kills cannot be handled.
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def expired():
        return stop_requested or bool(args.max_hours and time.perf_counter() - started >= args.max_hours * 3600)

    def stopping_reason():
        return 'stop requested' if stop_requested else 'time budget reached'

    def save(path):
        atomic_torch_save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                               amp_scaler_state_dict=scaler.state_dict(), training_state=state,
                               model_config=config, objective=objective, dataset_fingerprint=fingerprint,
                               splits=splits, training_size=SIZE, spacing=SPACING,
                               elapsed_seconds=prior_seconds + time.perf_counter() - started,
                               shuffle_rng_state=shuffle_rng.getstate(), torch_rng_state=torch.get_rng_state(),
                               cuda_rng_state=torch.cuda.get_rng_state_all(),
                               torch_version=str(torch.__version__)), path)

    reason = 'epoch limit reached'
    try:
        while state['epoch'] <= args.epochs:
            if expired():
                reason = stopping_reason()
                break
            epoch = state['epoch']
            if state['order'] is None:
                state['order'] = list(range(len(splits['train'])))
                shuffle_rng.shuffle(state['order'])
            model.train()
            with RobotProgress(len(splits['train']), f'Epoch {epoch}/{args.epochs}') as progress:
                progress.update(state['cursor'])
                while state['cursor'] < len(state['order']):
                    if expired():
                        break
                    record = splits['train'][state['order'][state['cursor']]]
                    values = training_step(model, optimizer, scaler, scans, record, device, args)
                    state['sums'] = [a+b for a, b in zip(state['sums'], values)]
                    state['cursor'] += 1
                    state['steps'] += 1
                    progress.update(state['cursor'], values[0], values[1])
                    if state['steps'] % args.save_every_steps == 0:
                        save(args.output_dir / 'last.pt')
            if state['cursor'] != len(state['order']):
                reason = stopping_reason()
                break
            averages = [v / len(splits['train']) for v in state['sums']]
            # Mark a completed epoch before saving; partial epochs preserve order/cursor.
            state.update(epoch=epoch+1, completed_epochs=epoch, cursor=0, order=None, sums=[0.] * 4)
            val, previews = None, []
            if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
                val, previews = validate(model, scans, splits['validation'], device, expired, args.preview_count)
                if val is not None:
                    improved = val[0] < state['best_score']
                    state['bad_validations'] = 0 if improved else state['bad_validations'] + 1
                    export_previews(previews, scans, args.output_dir / 'validation_latest', epoch)
                    if improved:
                        state.update(best_score=val[0], best_epoch=epoch)
                        save(args.output_dir / 'best.pt')
                        export_previews(previews, scans, args.output_dir / 'validation_best', epoch)
            row = dict(epoch=epoch, steps=state['steps'], elapsed_hours=(prior_seconds + time.perf_counter()-started)/3600,
                       train_total=averages[0], train_foreground_mae=averages[1],
                       train_background_mae=averages[2], train_kl_mean=averages[3])
            if val is not None:
                row.update(zip(LOG_FIELDS[-4:], val))
            with log.open('a', newline='') as handle:
                csv.DictWriter(handle, fieldnames=LOG_FIELDS).writerow(row)
            save(args.output_dir / 'last.pt')
            print(f'Epoch {epoch}: train cardiac MAE={averages[1]:.6f}' +
                  (f'; validation cardiac MAE={val[0]:.6f}' if val is not None else '') +
                  f'; best epoch={state["best_epoch"]}', flush=True)
            if args.patience and state['bad_validations'] >= args.patience:
                reason = 'early stopping'
                break
    except KeyboardInterrupt:
        reason = 'interrupted by user'
        print('\nSaving resumable checkpoint...', flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError('Full 208^3 training exceeded VRAM. No smaller input selected. '
                           'For a smaller model, start a NEW output folder with --channels 16 32 32. '
                           'Resume from the last saved checkpoint with the same configuration if retrying.') from exc
    # Clear any leftover gradients before saving.
    optimizer.zero_grad(set_to_none=True)
    save(args.output_dir / 'last.pt')
    summary = dict(reason=reason, completed_epochs=state['completed_epochs'], total_steps=state['steps'],
                   best_epoch=state['best_epoch'], best_validation_foreground_mae=(state['best_score'] if math.isfinite(state['best_score']) else None),
                   invocation_hours=(time.perf_counter()-started)/3600, total_hours=(prior_seconds+time.perf_counter()-started)/3600,
                   test_set_evaluated=False)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Peak allocated VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB')
    print(f'Finished: {reason}. Completed epochs: {state["completed_epochs"]}; steps: {state["steps"]}.')
    print(f'Runtime: {summary["invocation_hours"]:.2f} h; best epoch: {state["best_epoch"]}.\nOutputs: {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
