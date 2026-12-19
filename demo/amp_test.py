"""Does TF32 or mixed precision speed up the training step of train_stgcn.py, and does it keep the training behaviour? MEASURE ONLY.

    .venv_train\\Scripts\\python.exe demo\\amp_test.py

Nothing of train_stgcn.py or profile_train.py is changed or rewritten: batch_of, build_network, load_inputs, split_clips, UPSTREAM and the
transforms are imported from train_stgcn, sync from profile_train. The augmented batches of all epochs are built ONCE on the CPU (seed 0,
the same batch order and the same shear and rotation draws as train_stgcn.run) and every mode trains on exactly those batches, so the
modes differ only in precision. Each mode: seed, fresh model with the same initial weights, Adam lr 1e-3, CrossEntropy, batch 32, float32 inputs, baseline
variant, cuda. Timing = host-to-device copy + forward + loss + backward + optimizer step of all batches of an epoch, synchronised before and
after (the CPU batch building is not part of it and is identical for all modes). Epoch 1 is the warm-up, epochs 2 to 4 are measured.
Data: data/train_landmarks_pilot only. Aggregate numbers only. Two CPU threads, no workers, no network.

Modes (TF32 flags set with the legacy allow_tf32 attributes only: in torch 2.14.1 mixing them with the new fp32_precision attributes raises):
  M0   float32, TF32 off for matmul AND cudnn (the mode asked for as "current")
  M0r  M0 once more: the run-to-run noise floor of plain float32
  M0d  float32 with the torch defaults left alone, which is what train_stgcn.py does today: matmul TF32 off, cudnn (convolution) TF32 ON
  M1   float32, TF32 on for matmul and cudnn
  M2   autocast float16 with a GradScaler (TF32 flags as M0)
  M3   autocast bfloat16 (TF32 flags as M0), only if torch.cuda.is_bf16_supported()
"""
import gc
import math
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import profile_train as pt
import train_stgcn as t

EPOCHS, WARMUP, BATCH = 8, 1, 32
MODES = [  # name, matmul tf32, cudnn tf32, autocast dtype, scaler
    ("M0", False, False, None, False),
    ("M0r", False, False, None, False),
    ("M0d", False, True, None, False),
    ("M1", True, True, None, False),
    ("M2", False, False, torch.float16, True),
    ("M3", False, False, torch.bfloat16, False),
]


def check_apis():
    print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)}, CPU threads {torch.get_num_threads()}")
    needed = {"torch.backends.cuda.matmul.allow_tf32": hasattr(torch.backends.cuda.matmul, "allow_tf32"),
              "torch.backends.cudnn.allow_tf32": hasattr(torch.backends.cudnn, "allow_tf32"),
              "torch.autocast": hasattr(torch, "autocast"), "torch.amp.GradScaler": hasattr(torch.amp, "GradScaler"),
              "torch.cuda.is_bf16_supported": hasattr(torch.cuda, "is_bf16_supported"),
              "torch.cuda.max_memory_allocated": hasattr(torch.cuda, "max_memory_allocated"),
              "torch.cuda.reset_peak_memory_stats": hasattr(torch.cuda, "reset_peak_memory_stats"),
              "torch.nn.utils.get_total_norm": hasattr(torch.nn.utils, "get_total_norm")}
    missing = [k for k, v in needed.items() if not v]
    if missing:
        sys.exit(f"STOP: missing in this torch: {missing}")
    print("defaults before any change: matmul allow_tf32", torch.backends.cuda.matmul.allow_tf32, "| cudnn allow_tf32",
          torch.backends.cudnn.allow_tf32, "| bf16 supported", torch.cuda.is_bf16_supported())


def prepare(train):
    """The augmented batches of every epoch, built once with the real batch_of: [[(x, y), ...] per epoch]."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    generator = torch.Generator()
    generator.manual_seed(0)
    coin = np.random.default_rng(1)
    transforms = t.pose_transforms.Compose([t.pose_transforms.ShearTransform(t.UPSTREAM["shear_std"]),
                                            t.pose_transforms.RotatationTransform(t.UPSTREAM["rotation_std"])])
    epochs = []
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), generator=generator).tolist()
        epochs.append([t.batch_of([train[i] for i in order[s:s + BATCH]], None, coin, transforms) for s in range(0, len(order), BATCH)])
    return epochs


def context(dtype):
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype is not None)


def set_flags(matmul, cudnn):
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn
    torch.backends.cudnn.deterministic = True                        # as train_stgcn.run
    torch.backends.cudnn.benchmark = False


def predict(model, dtype, batches, device):
    model.eval()
    out = []
    with torch.no_grad(), context(dtype):
        for x in batches:
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out)


def train_mode(name, matmul, cudnn, dtype, use_scaler, epochs, fixed_x, device):
    set_flags(matmul, cudnn)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)                                              # the same initial weights and dropout masks in every mode
    model = t.build_network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t.UPSTREAM["lr"])
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    ce = torch.nn.CrossEntropyLoss()
    init_logits = predict(model, dtype, [fixed_x], device)
    torch.cuda.reset_peak_memory_stats()
    seconds, losses, bad_loss, bad_grad, skipped = [], [], 0, 0, 0
    for epoch in epochs:
        model.train(True)
        optimizer.zero_grad()
        batch_losses, grad_flags = [], []
        pt.sync(torch.device("cuda"))
        began = time.perf_counter()
        for x, y in epoch:
            x, y = x.to(device), y.to(device)
            with context(dtype):
                loss = ce(model(x), y)
            (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.unscale_(optimizer)
            grad_flags.append(~torch.isfinite(torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])))
            if scaler:
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped += int(scaler.get_scale() < before)
            else:
                optimizer.step()
            optimizer.zero_grad()
            batch_losses.append(loss.item())
        pt.sync(torch.device("cuda"))
        seconds.append(time.perf_counter() - began)
        bad_grad += int(torch.stack(grad_flags).sum())
        bad_loss += sum(not math.isfinite(v) for v in batch_losses)
        losses.append(sum(batch_losses) / len(batch_losses))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    result = {"name": name, "seconds": seconds, "losses": losses, "peak_mib": peak, "bad_loss": bad_loss, "bad_grad": bad_grad,
              "skipped": skipped, "init_logits": init_logits, "state": {k: v.cpu() for k, v in model.state_dict().items()},
              "model": model, "optimizer": optimizer}
    return result


def main():
    if not torch.cuda.is_available():
        sys.exit("STOP: no cuda device; run this with .venv_train")
    device = torch.device("cuda")
    check_apis()
    modes = [m for m in MODES if m[3] is not torch.bfloat16 or torch.cuda.is_bf16_supported()]
    if len(modes) < len(MODES):
        print("bfloat16 is not supported on this GPU: M3 skipped")
    _, rows, clips = t.load_inputs(t.VOCAB, pt.PILOT)
    train, _, _ = t.split_clips(rows, clips)
    print(f"pilot clips {len(clips)}, train clips {len(train)} per epoch ({math.ceil(len(train) / BATCH)} batches of {BATCH}), {EPOCHS} epochs, "
          f"epoch 1 = warm-up, epochs {WARMUP + 1}-{WARMUP + 3} timed")
    epochs = prepare(train)
    fixed_x, fixed_y = t.batch_of(clips[:BATCH])
    eval_batches = [t.batch_of(clips[s:s + 64])[0] for s in range(0, len(clips), 64)]
    labels = torch.tensor([c["gloss_id"] for c in clips])

    results = {}
    for name, matmul, cudnn, dtype, use_scaler in modes:
        r = train_mode(name, matmul, cudnn, dtype, use_scaler, epochs, fixed_x, device)
        r["trained_all"] = predict(r["model"], dtype, eval_batches, device)
        r["trained_fixed"] = r["trained_all"][:BATCH]
        del r["model"], r["optimizer"]
        results[name] = r
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {name} done", flush=True)

    # M0's trained weights evaluated under every mode's precision: the pure effect of precision on inference
    base_state = results["M0"]["state"]
    for name, matmul, cudnn, dtype, _ in modes:
        set_flags(matmul, cudnn)
        model = t.build_network().to(device)
        model.load_state_dict(base_state)
        results[name]["m0_weights_all"] = predict(model, dtype, eval_batches, device)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    set_flags(False, False)
    model = t.build_network().to(device)
    model.load_state_dict(base_state)
    m0_ref = predict(model, None, eval_batches, device)

    names = [m[0] for m in modes]
    m0 = results["M0"]
    print("\n==== speed and memory (training step incl. host-to-device; CPU batch building excluded, same for all modes)")
    print(f"{'mode':5s} {'warm-up s':>10s} {'measured s/epoch (3)':>22s} {'speed-up vs M0':>15s} {'peak GPU MiB':>13s}")
    base_time = sum(m0["seconds"][WARMUP:WARMUP + 3]) / 3
    for n in names:
        r = results[n]
        measured = r["seconds"][WARMUP:WARMUP + 3]
        mean = sum(measured) / 3
        print(f"{n:5s} {r['seconds'][0]:10.2f} {mean:10.2f} ({', '.join(f'{s:.2f}' for s in measured)}) {base_time / mean:11.2f}x {r['peak_mib']:13.0f}")

    print("\n==== (a) training loss per epoch (mean of the batch losses, same batches in every mode)")
    print(f"{'epoch':>5s} " + " ".join(f"{n:>9s}" for n in names))
    for e in range(EPOCHS):
        print(f"{e + 1:5d} " + " ".join(f"{results[n]['losses'][e]:9.4f}" for n in names))
    print("\nrelative difference to M0 in percent, per epoch (and the largest over the modes besides M0r)")
    print(f"{'epoch':>5s} " + " ".join(f"{n:>9s}" for n in names if n != "M0") + f" {'largest':>9s}")
    for e in range(EPOCHS):
        diffs = {n: abs(results[n]["losses"][e] - m0["losses"][e]) / m0["losses"][e] * 100 for n in names if n != "M0"}
        print(f"{e + 1:5d} " + " ".join(f"{diffs[n]:9.3f}" for n in diffs) + f" {max(v for n, v in diffs.items() if n != 'M0r'):9.3f}")

    print("\n==== (b) non-finite values")
    print(f"{'mode':5s} {'non-finite loss':>16s} {'non-finite grad steps':>22s} {'steps skipped by the scaler':>28s}")
    for n in names:
        r = results[n]
        print(f"{n:5s} {r['bad_loss']:16d} {r['bad_grad']:22d} {r['skipped'] if n == 'M2' else 'n/a':>28}")
    print(f"(steps per mode: {EPOCHS * math.ceil(len(train) / BATCH)})")

    print("\n==== (c) logits and predictions against M0")
    print(f"{'mode':5s} {'init weights: max |dlogit| (fixed batch)':>42s} {'M0 weights in this precision: max |dlogit|':>44s} "
          f"{'top-1 agree':>12s} {'own trained: max |dlogit|':>26s} {'top-1 agree':>12s} {'top-1 vs labels':>16s}")
    for n in names:
        r = results[n]
        init = float((r["init_logits"] - m0["init_logits"]).abs().max())
        cross = float((r["m0_weights_all"][:BATCH] - m0_ref[:BATCH]).abs().max())
        agree_cross = float((r["m0_weights_all"].argmax(1) == m0_ref.argmax(1)).float().mean()) * 100
        own = float((r["trained_fixed"] - m0["trained_fixed"]).abs().max())
        agree_own = float((r["trained_all"].argmax(1) == m0["trained_all"].argmax(1)).float().mean()) * 100
        acc = float((r["trained_all"].argmax(1) == labels).float().mean()) * 100
        print(f"{n:5s} {init:42.3e} {cross:44.3e} {agree_cross:11.1f}% {own:26.3e} {agree_own:11.1f}% {acc:15.1f}%")
    print(f"(top-1 agreement over all {len(clips)} pilot clips in eval mode; 'own trained' = each mode's own weights after {EPOCHS} epochs in its own precision, "
          f"so it includes the training divergence; 'M0 weights' = the same M0 weights run in each precision)")
    print(f"logit scale for reference: M0 trained fixed-batch logits have mean |value| {float(m0['trained_fixed'].abs().mean()):.3f}, max {float(m0['trained_fixed'].abs().max()):.3f}")


if __name__ == "__main__":
    main()
