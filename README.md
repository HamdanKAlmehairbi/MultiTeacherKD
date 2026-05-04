# TinyML Teacher Alternation

Hard-switched BCD multi-teacher KD with CKA-saturation triggers for edge-scale students.

See [`PROJECT.md`](PROJECT.md) for the full method, hypotheses, pilot results, and paper references.

## Install

```bash
pip install -e .
```

## Quick test (local, uses smoke teachers)

```bash
python scripts/train_student.py +experiment=smoke
python scripts/train_bcd.py +experiment=bcd_smoke +teacher_g_ckpt=<Tg> +teacher_s_ckpt=<V1> +cache_g=<path> +cache_s=<path> +probe_g=<path> +probe_s=<path>
```

## Headline run (HPC)

Ship `HPC-Content/` to your cluster and follow `HPC-Content/README.md`. Self-contained: code, teachers, caches, CIFAR-100-C, SLURM scripts, conda spec.

## Layout

```
PROJECT.md       # master doc: method, hypotheses, results, papers
src/             # package (controller, losses, datasets, training, edge)
scripts/         # Hydra entrypoints
configs/         # Hydra config tree
HPC-Content/     # self-contained HPC bundle (3 GB)
```
