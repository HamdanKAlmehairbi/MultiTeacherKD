import os
from pathlib import Path

import yaml

from scripts.run_manifest import (load_manifest, plan_jobs, JobStatus)


def test_load_manifest_returns_jobs(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text(yaml.safe_dump({
        "common": {"cache_g": "cache/Tg/logits.pt"},
        "jobs": [
            {"name": "flip-s0", "script": "scripts/train_flip.py",
             "output_dir": "outputs/flip_test/s0",
             "overrides": {"seed": 0, "optim.epochs": 4}},
            {"name": "flip-s1", "script": "scripts/train_flip.py",
             "output_dir": "outputs/flip_test/s1",
             "overrides": {"seed": 1, "optim.epochs": 4}},
        ]
    }))
    jobs = load_manifest(m)
    assert len(jobs) == 2
    assert jobs[0]["name"] == "flip-s0"
    assert jobs[0]["overrides"]["cache_g"] == "cache/Tg/logits.pt"  # merged from common


def test_plan_jobs_marks_done_runs(tmp_path):
    out = tmp_path / "outputs"
    (out / "a").mkdir(parents=True)
    (out / "a" / "student.pt").touch()
    (out / "b").mkdir(parents=True)
    (out / "b" / "student.pt.ckpt").touch()

    jobs = [
        {"name": "a", "script": "scripts/x.py", "output_dir": str(out / "a"), "overrides": {}},
        {"name": "b", "script": "scripts/x.py", "output_dir": str(out / "b"), "overrides": {}},
        {"name": "c", "script": "scripts/x.py", "output_dir": str(out / "c"), "overrides": {}},
    ]
    statuses = [plan_jobs(j) for j in jobs]
    assert statuses[0] == JobStatus.DONE
    assert statuses[1] == JobStatus.RESUMABLE
    assert statuses[2] == JobStatus.PENDING
