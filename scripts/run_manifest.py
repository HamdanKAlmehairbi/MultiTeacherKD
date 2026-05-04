"""Sequential experiment orchestrator.

Reads a YAML manifest of jobs and runs them one at a time on a single GPU.
Skips jobs whose output_dir contains student.pt (done). Resumes jobs whose
output_dir contains student.pt.ckpt. Logs every job to outputs/manifest_runs.log.
"""
import argparse
import enum
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


class JobStatus(enum.Enum):
    DONE = "done"
    RESUMABLE = "resumable"
    PENDING = "pending"


def load_manifest(path):
    with open(path, "r") as f:
        m = yaml.safe_load(f)
    common = m.get("common", {}) or {}
    jobs = []
    for j in m["jobs"]:
        overrides = dict(common)
        overrides.update(j.get("overrides", {}) or {})
        jobs.append({
            "name": j["name"],
            "script": j["script"],
            "output_dir": j["output_dir"],
            "overrides": overrides,
        })
    return jobs


def plan_jobs(job):
    od = Path(job["output_dir"])
    if (od / "student.pt").exists():
        return JobStatus.DONE
    if (od / "student.pt.ckpt").exists():
        return JobStatus.RESUMABLE
    return JobStatus.PENDING


def _format_overrides(overrides):
    parts = []
    for k, v in overrides.items():
        if k.startswith("+"):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v}")
    return parts


def run_job(job, master_log):
    od = Path(job["output_dir"])
    od.mkdir(parents=True, exist_ok=True)
    status = plan_jobs(job)
    if status == JobStatus.DONE:
        master_log.write(f"[skip] {job['name']} already done\n")
        master_log.flush()
        return 0
    cmd = [sys.executable, job["script"]] + _format_overrides(job["overrides"])
    cmd.append(f"output_dir={job['output_dir']}")
    if status == JobStatus.RESUMABLE:
        cmd.append(f"+resume_from={od / 'student.pt.ckpt'}")
    master_log.write(f"[start] {job['name']} status={status.value} cmd={' '.join(cmd)}\n")
    master_log.flush()
    t0 = time.time()
    proc = subprocess.run(cmd)
    dt = time.time() - t0
    master_log.write(f"[end]   {job['name']} rc={proc.returncode} dur_s={dt:.1f}\n")
    master_log.flush()
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", help="Path to YAML manifest")
    ap.add_argument("--log", default="outputs/manifest_runs.log")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    jobs = load_manifest(args.manifest)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a") as master_log:
        master_log.write(f"\n=== manifest {args.manifest} @ {time.strftime('%F %T')} ===\n")
        for j in jobs:
            rc = run_job(j, master_log)
            if rc != 0 and args.stop_on_fail:
                master_log.write(f"[abort] stop-on-fail tripped on {j['name']}\n")
                sys.exit(rc)


if __name__ == "__main__":
    main()
