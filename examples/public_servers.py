"""Isolated, sequential localhost servers for the public benchmark."""

from contextlib import contextmanager
from importlib.metadata import version
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import build_opener, ProxyHandler


def command(engine, args, port, temp):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("INFERENCE_API_KEY", None)
    env.pop("INFERENCE_LORA_ADMIN_KEY", None)
    host = "127.0.0.1"
    slots = str(max(args.concurrency))
    context = max(512, args.length + args.steps + 16)
    if engine == "native":
        cmd = [sys.executable, "-m", "inference_engine.server", "--model", str(args.checkpoint),
               "--offline", "--port", port, "--device", "mps", "--precision", "fp16",
               "--attention", "metal-decode", "--fuse-projections", "--batch-size", slots,
               "--slots", slots, "--batch-tokens", str(int(slots) * ((context + 15) // 16) * 16),
               "--max-tokens", str(args.steps)]
        label = "torch " + version("torch")
    elif engine == "mlx":
        cmd = [sys.executable, "-m", "mlx_lm.server", "--model", str(args.mlx_path),
               "--host", host, "--port", port, "--prompt-cache-size", "0"]
        label = "mlx-lm " + version("mlx-lm") + ", mlx " + version("mlx")
    elif engine == "llama":
        cmd = [args.llama_server, "-m", str(args.gguf), "--alias", "local", "--host", host,
               "--port", port, "-ngl", "99", "-np", slots, "-c", str(context * int(slots))]
        label = args.llama_build or binary_version(args.llama_server)
    else:
        env.update(OLLAMA_HOST=f"{host}:{port}", OLLAMA_MODELS=str(temp / "models"),
                   OLLAMA_NUM_PARALLEL=slots, OLLAMA_CONTEXT_LENGTH=str(context),
                   OLLAMA_NO_CLOUD="1")
        cmd = [args.ollama, "serve"]
        label = binary_version(args.ollama)
    return cmd, env, label


def binary_version(binary):
    result = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=15)
    text = (result.stdout or result.stderr).strip() or "unknown"
    return text.splitlines()[-1] if "ollama" in binary else text[-300:]


@contextmanager
def serve(engine, args):
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        url = "http://127.0.0.1:" + port
        cmd, env, label = command(engine, args, port, temp)
        log = temp / "server.log"
        with log.open("wb") as output:
            process = subprocess.Popen(cmd, env=env, stdout=output, stderr=output,
                                       start_new_session=True)
            try:
                endpoint = {"ollama": "/api/version", "mlx": "/v1/models"}.get(engine, "/health")
                local = build_opener(ProxyHandler({}))
                deadline = time.monotonic() + args.timeout
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        with local.open(url + endpoint, timeout=2):
                            break
                    except OSError:
                        time.sleep(.2)
                else:
                    raise RuntimeError(f"{engine} failed to become ready")
                if engine == "ollama":
                    recipe = temp / "Modelfile"
                    recipe.write_text(f'FROM "{args.gguf.resolve()}"\n')
                    subprocess.run([args.ollama, "create", "ie-bench", "-f", str(recipe)],
                                   check=True, env=env, stdout=output, stderr=output, timeout=args.timeout)
                yield url, label
            except Exception:
                print(log.read_text(errors="replace")[-1400:], file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
