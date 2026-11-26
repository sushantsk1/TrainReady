"""Benchmark TrainReady cold-start, scaling, near-search, model, and report size (§13)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from generate_benchmark import (  # noqa: E402
    generate_benchmark_corpus,
    generate_model_corpus,
    generate_near_corpus,
)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _measure_command(cmd: list[str]) -> tuple[float, float, str]:
    """Run command in fresh subprocess, measuring wall time and peak RSS (MiB)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
    )
    peak_rss = 0
    ps_proc = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            mem = ps_proc.memory_info().rss
            peak_rss = max(peak_rss, mem)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.02)

    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark worker failed ({proc.returncode}): {stderr}")
    return elapsed, peak_rss / (1024 * 1024), stdout.strip()


def _measure_subprocess(code: str) -> tuple[float, float, str]:
    return _measure_command([sys.executable, "-c", code])


def _run_repeated_cmd(cmd: list[str], *, warmups: int = 1, runs: int = 3) -> dict[str, Any]:
    for _ in range(warmups):
        _measure_command(cmd)
    times: list[float] = []
    rss_vals: list[float] = []
    last_out = ""
    for _ in range(runs):
        elapsed, peak_mib, out = _measure_command(cmd)
        times.append(elapsed)
        rss_vals.append(peak_mib)
        last_out = out
    return {
        "median_s": round(statistics.median(times), 4),
        "times_s": [round(t, 4) for t in times],
        "max_rss_mib": round(max(rss_vals), 2),
        "median_rss_mib": round(statistics.median(rss_vals), 2),
        "last_output": last_out,
    }


def _run_repeated(code: str, *, warmups: int = 1, runs: int = 3) -> dict[str, Any]:
    return _run_repeated_cmd([sys.executable, "-c", code], warmups=warmups, runs=runs)


def _build_bench_tokenizer(dest_dir: Path) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "<|user|>": 3,
        "<|assistant|>": 4,
        "hello": 5,
        "world": 6,
        "question": 7,
        "answer": 8,
        "one": 9,
        "two": 10,
        "three": 11,
        "four": 12,
        "alpha": 13,
        "beta": 14,
        " ": 15,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(prefix="##")
    tpl = (
        "{% for m in messages %}"
        "{{ '<|' + m.role + '|>' }}"
        "{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}"
        "{{ ' ' }}{% endfor %}"
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        model_max_length=512,
        chat_template=tpl,
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(dest_dir))
    return dest_dir


def run_benchmarks(*, quick: bool = False) -> dict[str, Any]:
    env_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "dependencies": {
            "pydantic": _pkg_version("pydantic"),
            "ijson": _pkg_version("ijson"),
            "transformers": _pkg_version("transformers"),
            "tokenizers": _pkg_version("tokenizers"),
            "datasketch": _pkg_version("datasketch"),
            "psutil": _pkg_version("psutil"),
        },
    }

    results: dict[str, Any] = {"environment": env_info, "scenarios": {}}

    # 1. Cold start: base import + --help
    results["scenarios"]["cold_start_help"] = _run_repeated_cmd(
        [sys.executable, "-m", "trainready", "--help"], warmups=1, runs=3
    )

    with tempfile.TemporaryDirectory(prefix="trainready_bench_") as tmpdir:
        tmp = Path(tmpdir)

        # 2. Dataset-only scaling: 1k, 10k, (100k unless --quick)
        sizes = [1_000, 10_000] if quick else [1_000, 10_000, 100_000]
        for n_rows in sizes:
            cdir = tmp / f"ds_{n_rows}"
            manifest = generate_benchmark_corpus(cdir, total_rows=n_rows, seed=42)
            t_p = cdir / manifest["train_file"]
            e_p = cdir / manifest["eval_file"]
            code = (
                "import json; from pathlib import Path; "
                "from trainready import audit; "
                f"rep = audit(Path(r'{t_p}'), eval_path=Path(r'{e_p}')); "
                "print(json.dumps({'train_valid': rep.datasets['train'].valid, "
                "'train_invalid': rep.datasets['train'].invalid, "
                "'dupes': rep.datasets['train'].exact_duplicate_rows}))"
            )
            res = _run_repeated(code, warmups=1, runs=3)
            res["manifest"] = manifest
            results["scenarios"][f"dataset_only_{n_rows}"] = res

        if not quick:
            t10 = results["scenarios"]["dataset_only_10000"]["median_s"]
            t100 = results["scenarios"]["dataset_only_100000"]["median_s"]
            results["scenarios"]["scaling_10k_to_100k_ratio"] = round(t100 / max(t10, 1e-6), 3)

        # 3. Near 10k benchmark (2k in quick mode)
        near_n = 2_000 if quick else 10_000
        near_p = generate_near_corpus(tmp / "near.jsonl", rows=near_n, seed=42)
        near_code = (
            "import json; from pathlib import Path; "
            "from trainready import AuditConfig, audit; "
            f"rep = audit(Path(r'{near_p}'), config=AuditConfig(near=True)); "
            "print(json.dumps({'assessed': rep.near_summary.assessed_unique_prompts, "
            "'capped': rep.near_summary.candidate_queries_capped}))"
        )
        results["scenarios"][f"near_{near_n}"] = _run_repeated(near_code, warmups=1, runs=3)

        # 4. Model analysis 10k ~256 tokens, 1 local fast tokenizer, 3 lengths (1k in quick mode)
        model_n = 1_000 if quick else 10_000
        tok_dir = _build_bench_tokenizer(tmp / "bench_tok")
        model_p = generate_model_corpus(tmp / "model.jsonl", rows=model_n, seed=42)
        model_code = (
            "import json; from pathlib import Path; "
            "from trainready import AuditConfig, audit; "
            f"cfg = AuditConfig(models=(r'{tok_dir}',), max_lengths=(128, 256, 512), "
            "loss_mode='assistant'); "
            f"rep = audit(Path(r'{model_p}'), config=cfg); "
            "print(json.dumps({'cells': len(rep.comparison), "
            "'tokenized': rep.comparison[0].tokenized_rows}))"
        )
        results["scenarios"][f"model_{model_n}_3lengths"] = _run_repeated(
            model_code, warmups=1, runs=3
        )

        # 5. Report size check: 100k issue events with 1000 examples <= 5 MiB JSON + HTML
        rep_n = 5_000 if quick else 100_000
        issue_p = tmp / "issues_100k.jsonl"
        with open(issue_p, "wb") as fh:
            for idx in range(rep_n):
                line = f'{{"prompt":"dup","completion":"dup","extra":{idx}}}\n'.encode()
                fh.write(line)
        report_code = (
            "import json; from pathlib import Path; "
            "from trainready import AuditConfig, audit; "
            "from trainready.reporting import render_audit_html, render_audit_json; "
            f"rep = audit(Path(r'{issue_p}'), config=AuditConfig(max_issues=1000)); "
            "jb = len(render_audit_json(rep).encode('utf-8')); "
            "hb = len(render_audit_html(rep).encode('utf-8')); "
            "print(json.dumps({'json_bytes': jb, 'html_bytes': hb, "
            "'combined_mib': round((jb+hb)/(1024*1024), 4), "
            "'total_issues': sum(rep.issues.by_severity.values()), "
            "'examples': len(rep.issues.examples), "
            "'omitted': rep.issues.examples_omitted}))"
        )
        results["scenarios"][f"report_size_{rep_n}_events"] = _run_repeated(
            report_code, warmups=1, runs=3
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrainReady performance benchmarks (§13).")
    parser.add_argument("--quick", action="store_true", help="Run reduced-size smoke benchmark.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output file path.")
    args = parser.parse_args()
    summary = run_benchmarks(quick=args.quick)
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
