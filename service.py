"""Serve the PEAR NVFP4 model on one or two SM120 TP4 replicas."""
import argparse
import csv
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen3.8-27B-PEAR"
CONTEXT = 262144


def check_models(full):
    lock = json.loads((ROOT / "models.lock.json").read_text())
    for model, manifest in lock.items():
        for name, meta in manifest["files"].items():
            path = ROOT / "models" / model / name
            if not path.is_file() or path.stat().st_size != meta["size"]:
                raise SystemExit(f"Missing or incomplete model asset: {path}")
            if full:
                with path.open("rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(8 << 20), b""):
                        digest.update(chunk)
                if digest.hexdigest() != meta["sha256"]:
                    raise SystemExit(f"SHA-256 mismatch: {path}")


def gpu_groups(selection):
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,compute_cap",
        "--format=csv,noheader,nounits",
    ], text=True)
    devices = {}
    for index, uuid, bus, capability in csv.reader(rows.splitlines(), skipinitialspace=True):
        devices[index] = devices[uuid] = (uuid, bus[-12:].lower(), capability)
    selected = selection.split(",") if selection is not None else list(dict.fromkeys(d[0] for d in devices.values()))
    if len(selected) not in (4, 8) or any(k not in devices for k in selected):
        raise SystemExit("Select four or eight visible GPUs by nvidia-smi index or UUID.")
    ordered = [devices[k] for k in selected]
    if len({gpu[0] for gpu in ordered}) != len(ordered) or any(gpu[2] != "12.0" for gpu in ordered):
        raise SystemExit("This optimized profile requires distinct SM120 GPUs.")
    for i in range(0, len(ordered), 4):
        group = ordered[i:i+4]
        nodes = {int((Path("/sys/bus/pci/devices") / bus / "numa_node").read_text()) for _, bus, _ in group}
        if len(nodes) != 1 or min(nodes) < 0:
            raise SystemExit("Each group of four GPUs must belong to one known NUMA node.")
        yield ",".join(g[0] for g in group), nodes.pop()


def engine(runtime, group, port, engine_port, max_images, prefix_cache_retention_interval=None):
    devices, numa = group
    target = ROOT / "models/NVFP4"
    draft = ROOT / "models/DFlash2"
    spec = {"method": "dflash", "model": str(draft), "num_speculative_tokens": 7}
    cmd = [
        str(runtime / "python/bin/numactl"), f"--cpunodebind={numa}", f"--membind={numa}",
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(target),
        "--tokenizer", str(target), "--chat-template", str(target / "chat_template.jinja"),
        "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--kv-cache-dtype", "fp8_e4m3",
        "--tensor-parallel-size", "4", "--pipeline-parallel-size", "1",
        "--max-model-len", str(CONTEXT), "--max-num-seqs", "64",
        "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.90",
        "--speculative-config", json.dumps(spec), "--reasoning-parser", "qwen3",
        "--limit-mm-per-prompt", json.dumps({"image": max_images, "video": 0}),
        "--enable-scale-out", "--middleware", "pear_mask.PearTokenMask", "--disable-log-requests",
    ]
    if prefix_cache_retention_interval is not None:
        cmd.extend(["--prefix-cache-retention-interval", str(prefix_cache_retention_interval)])
    env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES=devices, OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
               CUDA_HOME=str(runtime / "cuda"), CUDNN_FRONTEND_CUDART_LIB_NAME="libcudart.so.13",
               VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="1", FLASHINFER_CUDA_ARCH_LIST="12.0f",
               VLLM_PORT=str(engine_port), VLLM_MAX_NUM_BAD_WORDS="256",
               VLLM_MAX_BAD_WORDS_TOTAL_TOKENS="1024", VLLM_NO_USAGE_STATS="1",
               PATH=os.pathsep.join([str(runtime / "python/bin"), str(runtime / "cuda/bin"), os.environ["PATH"]]))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    return cmd, env


def proxy_config(host, port, backends):
    bind = f"[{host}]" if host.version == 6 else str(host)
    servers = [f"    server gpu{i} 127.0.0.1:{p} check inter 2s rise 1 fall 2" for i, p in enumerate(backends)]
    return "\n".join([
        "global", "    maxconn 2048", "    nbthread 4", "defaults", "    mode http",
        "    timeout connect 5s", "    timeout client 1h", "    timeout server 1h", "    retries 0",
        "frontend inference", f"    bind {bind}:{port}", "    default_backend replicas",
        "backend replicas", "    balance hdr(X-PEAR-Session)", "    hash-type consistent",
        "    option httpchk GET /health", "    http-check expect status 200", *servers, "",
    ])


def supervise(commands):
    children = []
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for cmd, env in commands:
            children.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        while not stopping:
            for child in children:
                if child.poll() is not None:
                    raise SystemExit(child.returncode or 1)
            time.sleep(0.3)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for child in children:
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    pass
            if sig == signal.SIGTERM:
                deadline = time.monotonic() + 20
                while any(c.poll() is None for c in children) and time.monotonic() < deadline:
                    time.sleep(0.2)
        for child in children:
            child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        help="Ordered GPU indices or UUIDs, four per NUMA group")
    parser.add_argument("--host", type=ipaddress.ip_address, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-images", type=int, default=CONTEXT)
    parser.add_argument("--prefix-cache-retention-interval", type=int,
                        help="Token interval between retained hybrid-cache checkpoints (0 for semantic boundaries only)")
    parser.add_argument("--check", action="store_true", help="Check local model sizes and runtime archive presence")
    parser.add_argument("--verify-models", action="store_true", help="Verify all model files with SHA-256")
    args = parser.parse_args()
    if args.prefix_cache_retention_interval is not None and args.prefix_cache_retention_interval < 0:
        parser.error("--prefix-cache-retention-interval must be nonnegative")
    check_models(args.verify_models)
    if args.check or args.verify_models:
        for line in (ROOT / "runtime.sha256").read_text().splitlines():
            archive = ROOT / "runtime" / line.split()[1]
            if not archive.is_file() or not archive.stat().st_size:
                parser.error(f"Missing bundled runtime archive {archive}")
        print("PEAR assets present" + (", model checksums verified" if args.verify_models else ""))
        return
    if not 1 <= args.max_images <= CONTEXT or not 1 <= args.port <= 65000:
        parser.error("Set --max-images to 1..262144 and --port to 1..65000")
    runtime = Path(sys.executable).resolve().parents[2]
    groups = list(gpu_groups(args.gpus))
    ports = [args.port + i + 1 for i in range(len(groups))]
    commands = [engine(runtime, group, ports[i], args.port + 100 * (i+1), args.max_images,
                       args.prefix_cache_retention_interval)
                for i, group in enumerate(groups)]
    with tempfile.TemporaryDirectory(prefix="pear-gateway-") as temp:
        config = Path(temp) / "haproxy.cfg"
        config.write_text(proxy_config(args.host, args.port, ports))
        env = dict(os.environ, LD_LIBRARY_PATH=str(runtime / "proxy/lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        proxy = str(runtime / "proxy/haproxy")
        subprocess.run([proxy, "-c", "-f", str(config)], env=env, check=True)
        commands.append(([proxy, "-db", "-f", str(config)], env))
        supervise(commands)


if __name__ == "__main__":
    main()
