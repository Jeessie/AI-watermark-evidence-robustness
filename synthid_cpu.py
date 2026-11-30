"""
Make transformers' SynthID-Text g-values reproducible on any machine (SynthID counterpart of
kgw_cpu.py).

transformers 4.46 builds the SynthID sampling table (the random 0/1 table that maps an n-gram
hash to a g-value) with `torch.randint` on a generator living on the model's device. CUDA and
CPU generators give different bits for the same seed, and CUDA differs by GPU model, so text
watermarked on one GPU would score as unwatermarked on another. The hashing itself is plain
int64 arithmetic and is device independent. We therefore draw the table on the CPU and move it
to the device; everything else is the upstream implementation.

Context convention (generation and detection must agree):
  * the upstream processor starts each sequence with an all-zero context, not the prompt, so
    we set skip_first_ngram_calls=True: the first ngram_len - 1 continuation tokens are not
    watermarked, and every watermarked token's context is made of continuation tokens only;
  * detection therefore scores continuation tokens only: position j (0-based) of the returned
    g-values belongs to continuation token j + ngram_len - 1;
  * a position whose (ngram_len - 1)-token context already occurred earlier in the
    continuation was left unwatermarked at generation; the upstream repetition mask marks it
    False and it must be excluded from scoring.

  proc = build_processor(watermark_cfg, keys, device)       # generation: pass in logits_processor
  reset(proc)                                               # before every generate() call
  g, mask = g_values_and_mask(proc, continuation_ids)       # detection

  python synthid_cpu.py --probe --device cuda               # compare upstream vs patched table
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor

ROOT = Path(__file__).resolve().parent
KEYS_PATH = ROOT / "configs/SynthID_keys_20.json"


def load_key_set(path, key_id, depth):
    """Return (keys, sha256 of the key file) for one frozen key set."""
    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw)
    if payload.get("watermark_family") != "synthid":
        raise ValueError(f"{path}: not a SynthID key file")
    keys = payload["key_sets"].get(str(key_id))
    if keys is None:
        raise ValueError(f"{path}: no key set for key_id {key_id}")
    if len(keys) != depth:
        raise ValueError(f"{path}: key set {key_id} has {len(keys)} keys, config expects {depth} layers")
    return [int(k) for k in keys], hashlib.sha256(raw).hexdigest()


def cpu_sampling_table(seed, size):
    """The sampling table, always drawn on the CPU generator."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(low=0, high=2, size=(size,), generator=generator, device="cpu")


def build_processor(watermark_cfg, keys, device):
    """Upstream SynthID logits processor with the sampling table drawn on the CPU."""
    proc = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=watermark_cfg["ngram_len"],
        keys=keys,
        sampling_table_size=watermark_cfg["sampling_table_size"],
        sampling_table_seed=watermark_cfg["sampling_table_seed"],
        context_history_size=watermark_cfg["context_history_size"],
        device=device,
        skip_first_ngram_calls=watermark_cfg["skip_first_ngram_calls"],
    )
    table = cpu_sampling_table(watermark_cfg["sampling_table_seed"], watermark_cfg["sampling_table_size"])
    proc.sampling_table = table.to(device)
    return proc


def reset(proc):
    """Clear per-sequence state; the processor keeps it across calls of one generate()."""
    proc.state = None


def table_fingerprint(table):
    """(md5 prefix, fraction of ones). The fraction of ones is the exact null mean of g."""
    bits = table.to("cpu", torch.int64).numpy().tobytes()
    return hashlib.md5(bits).hexdigest()[:10], float(table.float().mean())


def g_values_and_mask(proc, continuation_ids):
    """g-values (n_pos x depth, 0/1) and repetition mask (n_pos) for one continuation.

    Position j belongs to continuation token j + ngram_len - 1 (see module docstring).
    """
    ids = torch.as_tensor([list(continuation_ids)], dtype=torch.long, device=proc.device)
    if ids.shape[1] < proc.ngram_len:
        raise ValueError(f"continuation shorter than ngram_len={proc.ngram_len}")
    with torch.no_grad():
        g = proc.compute_g_values(ids)[0]
        mask = proc.compute_context_repetition_mask(ids)[0]
    return g.cpu().tolist(), [bool(m) for m in mask.cpu().tolist()]


def probe(device, seed, size):
    """Show whether the upstream (device-built) table differs from the CPU table here."""
    upstream = torch.randint(0, 2, (size,), generator=torch.Generator(device=device).manual_seed(seed),
                             device=device)
    up_md5, up_mean = table_fingerprint(upstream)
    cpu_md5, cpu_mean = table_fingerprint(cpu_sampling_table(seed, size))
    name = torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu"
    print(f"torch {torch.__version__} on {name}")
    print(f"  upstream table ({device}): md5={up_md5} ones={up_mean:.6f}")
    print(f"  patched table  (cpu)     : md5={cpu_md5} ones={cpu_mean:.6f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--size", type=int, default=65536)
    args = ap.parse_args()
    if args.probe:
        probe(args.device, args.seed, args.size)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
