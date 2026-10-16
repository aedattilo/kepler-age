"""
Shared helpers for writing per-figure metrics text files to paper/metrics/.

Every plotting script that makes a paper figure also drops a companion .txt of
the numbers behind it, so the values quoted in the text have a single source.

Naming convention (see the task spec):
    paper/metrics/{base}_{model}[_ensemble]_{nstars:05d}.txt
where "_ensemble" is appended for ensembled models and the n_stars suffix is
omitted when a figure is not tied to a single sample size (e.g. sweep-derived).
The same identifying info is also written into the file header.
"""

import os
from datetime import date

METRICS_DIR = "paper/metrics"


def metrics_path(base, model, nstars=None, ensemble=False):
    """Path under paper/metrics following the naming convention."""
    os.makedirs(METRICS_DIR, exist_ok=True)
    tag = f"{model}_ensemble" if ensemble else model
    if nstars is not None:
        tag += f"_{int(nstars):05d}"
    return os.path.join(METRICS_DIR, f"{base}_{tag}.txt")


def header(title, model, nstars=None, ensemble=False, extra=None):
    """Standard comment header identifying the source of the metrics."""
    lines = [
        f"# {title}",
        f"# model    : {model}{' (ensemble)' if ensemble else ''}",
    ]
    if nstars is not None:
        lines.append(f"# n_stars  : {int(nstars)}")
    for line in extra or []:
        lines.append(f"# {line}")
    lines.append(f"# generated: {date.today().isoformat()}")
    lines.append("")
    return "\n".join(lines) + "\n"


def is_ensemble(eval_dir):
    """True if an eval dir's config.json marks it as an ensemble."""
    import json

    cfg = os.path.join(eval_dir, "config.json")
    if os.path.exists(cfg):
        with open(cfg) as f:
            return bool(json.load(f).get("ensemble", False))
    return False


def write(path, header_text, table_text):
    """Write header + table to `path` and echo where it went."""
    with open(path, "w") as f:
        f.write(header_text)
        f.write(table_text.rstrip("\n") + "\n")
    print(f"wrote {path}")
