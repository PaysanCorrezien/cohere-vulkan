#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["jiwer>=3.0", "whisper-normalizer", "psutil", "nvidia-ml-py"]
# ///
"""Compare the Cohere v2 setups of this checkout with the build before the lean work.

    uv run scripts/cohere-vulkan/product_bench.py

The first run builds both versions and downloads what is missing: models from
Hugging Face (about 2.8 GB) and LibriSpeech test-clean (350 MB). Everything
goes under build/product-bench, clips under samples/wer.

Speed is measured on 5-second, 2-minute and 5-minute recordings cut from
samples/dots-full.wav. Setups alternate in rounds. Round 0 fills the shader
cache and gives the word errors; only later rounds count for speed. Times are
the engine's own mel + encode + decode. Loading is timed apart, with the model
file already in the OS file cache. Memory is the highest peak of any run, the
word-error clips included, without that file cache. Keep the machine idle and
plugged in while it runs.

GPU memory comes from NVML (NVIDIA on Linux), DRM fdinfo (other Linux drivers)
or the Windows GPU process counters. It is left empty when none of them answers.
On integrated GPUs, GPU memory and RAM can count the same pages twice.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import jiwer
import psutil
from whisper_normalizer.english import EnglishTextNormalizer

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "build/product-bench"
REFERENCE = Path(__file__).resolve().parent / "results/rtx3060.json"
# seconds: how many cuts are averaged
LENGTHS = {5: 8, 120: 2, 300: 1}
BASELINE = "075d74df8fe82f5de7ae3b3b61e96ff7344b6cd9"
HF = "https://huggingface.co"
Q4 = "cohere-transcribe-2.0-Q4_K_M.gguf"
Q3 = "cohere-transcribe-2.0-Q3_K_M.gguf"
NANO = "cohere-transcribe-2.0-nano-Q4_K_M.gguf"
HEAD = "cohere-transcribe-2.0-draft-en-Q8_0.gguf"
NANO_HEAD = "cohere-transcribe-2.0-nano-draft-en-Q8_0.gguf"
URLS = {
    Q4: f"{HF}/handy-computer/cohere-transcribe-2.0-gguf/resolve/main/{Q4}",
    NANO: f"{HF}/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/{NANO}",
    **{f: f"{HF}/paysan/cohere-transcribe-2.0-vulkan-gguf/resolve/main/{f}" for f in (Q3, HEAD, NANO_HEAD)},
}
# name: (label, family, build, model, draft head, encoder blocks kept loaded, extra CLI options)
SETUPS = {
    "2b-before": ("2B before", "2b", "before", Q4, None, None, []),
    "2b-before-plain": ("2B before, word timestamps off", "2b", "before", Q4, None, None, ["--timestamps", "none"]),
    "2b": ("2B", "2b", "now", Q3, None, None, []),
    "2b-draft": ("2B + draft head", "2b", "now", Q3, HEAD, None, []),
    "2b-disk": ("2B, encoder from disk", "2b", "now", Q3, None, 0, []),
    "2b-draft-disk": ("2B + draft head, encoder from disk", "2b", "now", Q3, HEAD, 0, []),
    "nano-before": ("Nano before", "nano", "before", NANO, None, None, []),
    "nano-before-plain": ("Nano before, word timestamps off", "nano", "before", NANO, None, None, ["--timestamps", "none"]),
    "nano": ("Nano", "nano", "now", NANO, None, None, []),
    "nano-draft": ("Nano + draft head", "nano", "now", NANO, NANO_HEAD, None, []),
    "nano-disk": ("Nano, encoder from disk", "nano", "now", NANO, None, 0, []),
    "nano-draft-disk": ("Nano + draft head, encoder from disk", "nano", "now", NANO, NANO_HEAD, 0, []),
}


def call(*cmd, **kw):
    print("+", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_cli(root: Path) -> Path | None:
    exe = "transcribe-cli" + (".exe" if os.name == "nt" else "")
    return next((p for p in (root / "bin" / exe, root / "bin/Release" / exe, root / exe) if p.is_file()), None)


def build(source: Path, out: Path, cmake_args: list[str]) -> Path:
    call("cmake", "-S", source, "-B", out, "-DTRANSCRIBE_VULKAN=ON",
         "-DCMAKE_BUILD_TYPE=Release", *cmake_args)
    call("cmake", "--build", out, "--config", "Release", "--parallel", os.cpu_count() or 4, "--target", "transcribe-cli")
    cli = find_cli(out)
    if not cli:
        sys.exit(f"no transcribe-cli under {out}")
    return cli


def download(name: str, folder: Path) -> Path:
    path = folder / name
    if not path.exists():
        print("downloading", URLS[name], flush=True)
        part = path.with_name(name + ".part")
        with urllib.request.urlopen(URLS[name]) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
            if f.tell() != int(r.headers["Content-Length"]):
                sys.exit(f"{name}: download was cut short, run again")
        part.replace(path)
    return path


def clips(count: int) -> list[dict]:
    manifest = REPO / "samples/wer/librispeech-test-clean.manifest.jsonl"
    if not manifest.exists():
        call("uv", "run", REPO / "scripts/wer/ingest.py", "librispeech", "--split", "test-clean")
    lines = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(1234).shuffle(lines)
    return [json.loads(line) for line in sorted(lines[:count] if count else lines)]


def recordings() -> list[tuple[int, str]]:
    folder, out = WORK / "clips", []
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(REPO / "samples/dots-full.wav")) as source:
        rate, frames = source.getframerate(), source.getnframes()
        for seconds, count in LENGTHS.items():
            for i in range(count):
                path = folder / f"{seconds}s-{i}.wav"
                source.setpos((frames - seconds * rate) * i // max(1, count - 1))
                with wave.open(str(path), "wb") as cut:
                    cut.setparams(source.getparams())
                    cut.writeframes(source.readframes(seconds * rate))
                out.append((seconds, str(path)))
    return out


class GpuMemory:
    """Highest GPU memory of one process, in MiB, or None when the driver does not say."""

    def __init__(self, pid: int):
        self.pid, self.peak, self.helper = pid, 0.0, None
        self.nvml = []
        if os.name == "nt":
            query = (f"while($true){{$s=0;Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
                     f"-Filter \"Name LIKE 'pid[_]{pid}[_]%'\"|%{{$s+=$_.DedicatedUsage+$_.SharedUsage}};"
                     f"[Console]::WriteLine($s);Start-Sleep -Milliseconds 100}}")
            self.helper = subprocess.Popen(["powershell", "-NoProfile", "-Command", query], stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._windows, daemon=True).start()
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            self.lib = pynvml
            self.nvml = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except Exception:
            pass

    def _windows(self):
        for line in self.helper.stdout:
            if line.strip().isdigit():
                self.peak = max(self.peak, int(line) / 1048576)

    def sample(self):
        if self.helper:
            return
        used = 0
        for gpu in self.nvml:
            for query in (self.lib.nvmlDeviceGetComputeRunningProcesses, self.lib.nvmlDeviceGetGraphicsRunningProcesses):
                try:
                    used = max([used, *(p.usedGpuMemory or 0 for p in query(gpu) if p.pid == self.pid)])
                except self.lib.NVMLError:
                    pass
        self.peak = max(self.peak, (used or self._fdinfo()) / 1048576)

    def _fdinfo(self) -> int:
        clients = {}
        try:
            entries = list(Path(f"/proc/{self.pid}/fdinfo").iterdir())
        except OSError:
            return 0
        for entry in entries:
            try:
                text = entry.read_text()
            except OSError:
                continue
            client = re.search(r"drm-client-id:\s*(\d+)", text)
            if not client:
                continue
            sizes = {"resident": 0, "memory": 0}
            for kind, value, unit in re.findall(r"^drm-(resident|memory)-\S+:\s*(\d+)\s*(KiB|MiB)?", text, re.M):
                sizes[kind] += int(value) * {"": 1, "KiB": 1024, "MiB": 1048576}[unit]
            clients[client[1]] = sizes["resident"] or sizes["memory"]
        return sum(clients.values())

    def close(self) -> float | None:
        if self.helper:
            self.helper.kill()
        return self.peak or None


def run(cli: Path, setup: tuple, files: dict, audio: list[str], extra: list[str], tag: str) -> dict:
    _, _, _, model, draft, resident, options = setup
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRANSCRIBE_COHERE_V2_")}
    if draft:
        env["TRANSCRIBE_COHERE_V2_DRAFT"] = str(files[draft])
    if resident is not None:
        env["TRANSCRIBE_COHERE_V2_RESIDENT_BLOCKS"] = str(resident)
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    listing, out, err = (logs / f"{tag}.{x}" for x in ("list", "jsonl", "log"))
    listing.write_text("\n".join([str(REPO / "samples/jfk.wav"), *audio]) + "\n", encoding="utf-8")
    cmd = [cli, "-m", files[model], "--backend", "vulkan", "-l", "en", *options, *extra, "--batch-jsonl", "--batch", listing]
    with out.open("w") as o, err.open("w") as e:
        child = subprocess.Popen([str(c) for c in cmd], env=env, stdout=o, stderr=e)
        gpu, proc, ram = GpuMemory(child.pid), psutil.Process(child.pid), 0
        while child.poll() is None:
            gpu.sample()
            try:
                info = proc.memory_info()
                ram = max(ram, getattr(info, "peak_wset", info.rss))
            except psutil.Error:
                pass
            time.sleep(0.02)
        vram = gpu.close()
    log = err.read_text(encoding="utf-8", errors="replace")
    if child.returncode:
        sys.exit(f"{tag} failed with code {child.returncode}, see {err}\n" + "\n".join(log.splitlines()[-15:]))
    if "draft unavailable" in log:
        sys.exit(f"{tag}: the draft head was refused, see {err}")
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    header, rows = rows[0], rows[2:]
    if [r["file"] for r in rows] != audio or any(r.get("error") for r in rows):
        sys.exit(f"{tag}: missing or failed clips, see {out}")
    return {"load": header["load_ms"], "ms": [r["mel_ms"] + r["encode_ms"] + r["decode_ms"] for r in rows],
            "vram": vram, "ram": ram / 1048576, "texts": [r["text"] for r in rows]}


def word_errors(refs: list[str], hyps: list[str]) -> tuple[int, int]:
    normal = EnglishTextNormalizer()
    pairs = [(normal(r), normal(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    score = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
    return score.substitutions + score.deletions + score.insertions, sum(len(r.split()) for r, _ in pairs)


def table(result: dict) -> str:
    reference = json.loads(REFERENCE.read_text(encoding="utf-8")) if REFERENCE.exists() else None
    out = [f"{result['device']}, {result['rounds']} rounds, {result['clips']} clips for word errors", "",
           "| Setup | 5 s | 2 min | 5 min | GPU + RAM, MiB | Files on disk | Load | Word errors | RTX 3060: 5 s / 2 min / 5 min |",
           "|---|---|---|---|---|---|---|---|---|"]
    lengths = [str(s) for s in LENGTHS]

    def change(rows, name, value):
        base = rows.get(SETUPS[name][1] + "-before")
        if not base or name.endswith("-before"):
            return ""
        return f"{100 * (value(rows[name]) / value(base) - 1):+.0f}%"

    rows = result["setups"]
    known = reference["setups"] if reference and reference["device"] != result["device"] else {}
    for name, r in rows.items():
        def cell(text, value):
            return f"{text} {change(rows, name, value)}".strip()

        cells = [cell(f"{r[k]:.0f} ms", lambda x, k=k: x[k]) for k in lengths]
        if r["vram"] is None:
            cells.append(f"? + {r['ram']:.0f}")
        else:
            total = r["vram"] + r["ram"]
            cells.append(cell(f"{r['vram']:.0f} + {r['ram']:.0f} = {total:.0f}", lambda x: x["vram"] + x["ram"]))
        cells.append(cell(f"{r['file'] / 1e6:.0f} MB", lambda x: x["file"]))
        cells.append(cell(f"{r['load']:.0f} ms", lambda x: x["load"]))
        cells.append(f"{r['errors']} ({100 * r['errors'] / r['words']:.2f}%)")
        if name in known:
            cells.append(" / ".join(change(known, name, lambda x, k=k: x[k]) for k in lengths).strip(" /"))
        elif known:
            cells.append("")
        out.append(f"| {SETUPS[name][0]} | " + " | ".join(cells) + " |")
    out += ["", "Percentages compare with the \"before\" row of the same model."]
    if known:
        out[-1] += " The last column is the same comparison on the reference card."
    else:
        out[2:4] = [line.rsplit("|", 2)[0] + "|" for line in out[2:4]]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=("2b", "nano"), help="measure one model")
    p.add_argument("--setups", help="comma-separated setups: " + ", ".join(SETUPS))
    p.add_argument("--rounds", type=int, default=5, help="timed rounds (default 5)")
    p.add_argument("--clips", type=int, default=200, help="test-clean clips for word errors, 0 for all 2,620 (default 200)")
    p.add_argument("--models", type=Path, default=WORK / "models", help="folder with the model files")
    p.add_argument("--cli", type=Path, help="transcribe-cli of this version, instead of building it")
    p.add_argument("--before-cli", type=Path, help="transcribe-cli of the earlier version, instead of building it")
    p.add_argument("--cmake-arg", action="append", default=[], help="extra option for both builds, repeatable")
    p.add_argument("--cli-arg", action="append", default=[], help="extra transcribe-cli option, such as --cli-arg=--device=1")
    p.add_argument("--out", type=Path, default=WORK / "result.json")
    a = p.parse_args()
    if a.rounds < 1:
        p.error("--rounds must be at least 1")
    names = a.setups.split(",") if a.setups else [n for n, s in SETUPS.items() if a.only in (None, s[1])]
    if unknown := set(names) - set(SETUPS):
        p.error(f"unknown setups: {', '.join(sorted(unknown))}")

    a.models.mkdir(parents=True, exist_ok=True)
    clis = {}
    if any(SETUPS[n][2] == "now" for n in names):
        if a.cli:
            clis["now"] = a.cli.resolve()
        else:
            clis["now"] = build(REPO, WORK / "now", a.cmake_arg)
    if any(SETUPS[n][2] == "before" for n in names):
        if a.before_cli:
            clis["before"] = a.before_cli.resolve()
        else:
            source = WORK / "before-src"
            if not source.exists():
                call("git", "-C", REPO, "worktree", "add", "--detach", source, BASELINE)
            clis["before"] = build(source, WORK / "before", a.cmake_arg)

    needed = {f for n in names for f in SETUPS[n][3:5] if f}
    files = {f: download(f, a.models.resolve()) for f in sorted(needed)}
    entries = clips(a.clips)
    audio, timed = [e["audio"] for e in entries], recordings()
    listed = subprocess.run([str(next(iter(clis.values()))), "--list-devices"], capture_output=True, text=True)
    device = re.search(r"^\s*\[\d+\] (.+)", listed.stdout + listed.stderr, re.M)
    runs = {n: {"load": [], "vram": [], "ram": [], **{s: [] for s in LENGTHS}} for n in names}
    errors = {}
    for i in range(a.rounds + 1):
        for name in names if i % 2 else names[::-1]:
            setup = SETUPS[name]
            measured = [run(clis[setup[2]], setup, files, [f for _, f in timed], a.cli_arg, f"{name}-{i}")]
            if i:
                runs[name]["load"].append(measured[0]["load"])
                for seconds in LENGTHS:
                    runs[name][seconds].append(
                        statistics.mean(ms for ms, (s, _) in zip(measured[0]["ms"], timed) if s == seconds))
            else:
                measured.append(run(clis[setup[2]], setup, files, audio, a.cli_arg, f"{name}-clips"))
                errors[name] = word_errors([e["ref_text"] for e in entries], measured[1]["texts"])
            for r in measured:
                runs[name]["vram"].append(r["vram"])
                runs[name]["ram"].append(r["ram"])
            print(f"round {i}/{a.rounds} {name}", flush=True)
    result = {"device": device[1] if device else "unknown GPU", "rounds": a.rounds, "clips": len(entries), "setups": {}}
    for name in names:
        r = runs[name]
        seen = [v for v in r["vram"] if v is not None]
        result["setups"][name] = {
            **{str(s): statistics.median(r[s]) for s in LENGTHS},
            "load": statistics.median(r["load"]), "file": sum(files[f].stat().st_size for f in SETUPS[name][3:5] if f),
            "vram": max(seen) if seen else None, "ram": max(r["ram"]),
            "errors": errors[name][0], "words": errors[name][1]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    text = table(result)
    a.out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
