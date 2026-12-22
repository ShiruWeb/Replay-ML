"""Offline batch-one CPU benchmarking and optional ONNX export."""
import argparse
import inspect
import json
import os
import platform
from pathlib import Path
from statistics import quantiles
from time import perf_counter_ns


OUTPUTS = ["xy", "key_logits", "edge_offsets"]


def summarize_ms(samples):
    if not samples:
        raise ValueError("no timings")
    cuts = quantiles(samples, n=100, method="inclusive") if len(samples) > 1 else [samples[0]] * 99
    return {"p50": cuts[49], "p95": cuts[94], "p99": cuts[98], "n": len(samples)}


def measure(make_steps, warmup, steps, repeat):
    if warmup < 0 or steps < 1 or repeat < 1:
        raise ValueError("warmup >= 0; steps and repeat >= 1 required")
    model, full = [], []
    warm = make_steps()
    for _ in range(warmup):
        next(warm)
    for _ in range(repeat):
        for _, _, inference_ms, full_ms in make_steps(steps):
            model.append(inference_ms)
            full.append(full_ms)
    return {"model_ms": summarize_ms(model), "full_step_ms": summarize_ms(full)}


def decode_edges(logits, held, np):
    """Decode [1,T,2,3] transition logits while keeping both key states valid."""
    transitions = np.empty((logits.shape[1], 2), dtype=np.int8)
    for t, frame in enumerate(logits[0]):
        edge = np.where(held, 2, 1)
        act = np.where(np.take_along_axis(frame, edge[:, None], axis=-1)[:, 0] > frame[:, 0], edge, 0)
        transitions[t] = act
        held ^= act != 0
    return transitions


def positive(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def create_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, help="Local torch .pt from training; omit for untrained model")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--features", type=Path, help="Local NPZ with float features[T,F]")
    inputs.add_argument("--synthetic", action="store_true", help="Random inputs; smoke only")
    p.add_argument("--input-dim", type=positive, help="Feature count for synthetic input if no checkpoint")
    p.add_argument("--hidden-dim", type=positive, default=96)
    p.add_argument("--model", default="gru", choices=["gru", "mlp"])
    p.add_argument("--chunk", type=positive, default=1, help="Consecutive input rows per forward call, not lookahead")
    p.add_argument("--threads", type=positive, default=1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=positive, default=1000, help="Measured calls per repeat")
    p.add_argument("--repeat", type=positive, default=3)
    p.add_argument("--export-onnx", type=Path, help="Also export fixed-shape ONNX, and benchmark ORT if installed")
    return p


def cpu_model():
    processor = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor()
    if processor:
        return processor
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return None


def run(args):
    import numpy as np
    import torch

    from .model import GRUPolicy, MLPPolicy

    if args.warmup < 0:
        raise ValueError("warmup must be >= 0")
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else {}
    kind = ck.get("model_kind", args.model)
    hidden_dim = ck.get("hidden_dim", args.hidden_dim)
    input_dim = ck.get("input_dim", args.input_dim)
    feature_is_synthetic = True if args.synthetic else None
    if args.synthetic:
        input_dim = input_dim or 32
        features = np.random.default_rng(42).standard_normal((args.chunk * 256, input_dim), dtype=np.float32)
    else:
        with np.load(args.features, allow_pickle=False) as data:
            features = np.ascontiguousarray(data["features"], dtype=np.float32)
            if "is_synthetic" in data.files:
                feature_is_synthetic = bool(data["is_synthetic"].item())
    if features.ndim != 2 or not features.size or not np.isfinite(features).all():
        raise ValueError("expected finite nonempty features[T,F]")
    if input_dim is not None and input_dim != features.shape[1]:
        raise ValueError("feature width differs from model input_dim")
    if len(features) < args.chunk:
        raise ValueError("feature sequence shorter than --chunk")
    n_chunks = len(features) // args.chunk
    x_shape = (1, args.chunk, features.shape[1])
    model = {"gru": GRUPolicy, "mlp": MLPPolicy}[kind](features.shape[1], hidden_dim=hidden_dim).eval()
    if ck:
        model.load_state_dict(ck["model_state"])
    config = dict(batch=1, chunk=args.chunk, threads=args.threads, warmup=args.warmup,
                  steps=args.steps, repeat=args.repeat, kind=kind, feature_frames=len(features),
                  dropped_tail_frames=len(features) % args.chunk,
                  parameters=sum(p.numel() for p in model.parameters()))
    report = {"scope": "synthetic smoke only" if feature_is_synthetic or ck.get("dataset_label") == "synthetic_non_gameplay" else "offline NPZ on this host",
              "checkpoint_dataset_label": ck.get("dataset_label"),
              "feature_is_synthetic": feature_is_synthetic,
              "trained_checkpoint": bool(ck), "host": {"os": platform.platform(),
              "machine": platform.machine(), "processor": cpu_model(),
              "python": platform.python_version(), "torch": torch.__version__}, "config": config,
              "timing_scope": "full step: feature slice + input conversion + inference + output conversion + legal key-transition decoding; excludes file load, map preprocessing, and scorer"}

    def hidden_numpy():
        return np.zeros((1, 1, hidden_dim), dtype=np.float32) if kind == "gru" else None

    def torch_infer(x, h):
        with torch.inference_mode():
            return model(x, h) if kind == "gru" else model(x)

    def torch_runner():
        def prepare(x, h):
            return torch.from_numpy(x), h
        def convert(out):
            return tuple(v.numpy() for v in out[:3]), out[3] if kind == "gru" else None
        h = hidden_numpy()
        if h is not None:
            h = torch.from_numpy(h)
        return prepare, lambda x, h: torch_infer(x, h), convert, h

    def maker(runner):
        def gen(limit=None):
            prepare, infer, convert, h = runner()
            held = np.zeros(2, dtype=bool)
            i = 0
            while limit is None or i < limit:
                full_start = perf_counter_ns()
                offset = (i % n_chunks) * args.chunk
                if i and offset == 0:
                    _, _, _, h = runner()
                    held.fill(False)
                x, h = prepare(features[offset:offset + args.chunk].reshape(x_shape), h)
                model_start = perf_counter_ns()
                out = infer(x, h)
                model_end = perf_counter_ns()
                arrays, h = convert(out)
                key_events = decode_edges(arrays[1], held, np)
                full_end = perf_counter_ns()
                yield arrays, key_events, (model_end - model_start) / 1e6, (full_end - full_start) / 1e6
                i += 1
        return gen

    report["pytorch"] = measure(maker(torch_runner), args.warmup, args.steps, args.repeat)
    if args.export_onnx:
        try:
            import onnx
        except ImportError as e:
            raise RuntimeError("--export-onnx requires onnx; install the optional ONNX dependencies") from e

        class Export(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.policy = model

            def forward(self, x, h=None):
                out = self.policy(x, h) if kind == "gru" else self.policy(x)
                return tuple(out) if kind == "gru" else tuple(out[:3])

        initial_x, initial_h = torch_runner()[0](features[:args.chunk].reshape(x_shape), torch_runner()[3])
        inputs = (initial_x, initial_h) if kind == "gru" else (initial_x,)
        export_args = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(Export().eval(), inputs, str(args.export_onnx), opset_version=17,
                          **export_args, input_names=["features"] + (["hidden"] if kind == "gru" else []),
                          output_names=OUTPUTS + (["next_hidden"] if kind == "gru" else []))
        onnx.checker.check_model(str(args.export_onnx))
        report["onnx"] = {"path": str(args.export_onnx), "checked_graph": True}
        try:
            import onnxruntime as ort
        except ImportError:
            report["onnx"]["parity"] = "not run: onnxruntime unavailable"
        else:
            so = ort.SessionOptions()
            so.intra_op_num_threads = args.threads
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            cold = perf_counter_ns()
            session = ort.InferenceSession(str(args.export_onnx), sess_options=so,
                                            providers=["CPUExecutionProvider"])
            report["onnx"]["session_create_ms"] = (perf_counter_ns() - cold) / 1e6

            def ort_runner():
                def infer(x, h):
                    arrs = {"features": x}
                    if h is not None:
                        arrs["hidden"] = h
                    return session.run(None, arrs)
                return (lambda x, h: (x, h), infer,
                        lambda out: (tuple(out[:3]), out[3] if kind == "gru" else None), hidden_numpy())

            parity_steps = min(n_chunks, 16)
            for torch_step, ort_step in zip(maker(torch_runner)(parity_steps), maker(ort_runner)(parity_steps)):
                for expected, actual in zip(torch_step[0], ort_step[0]):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5)
                np.testing.assert_array_equal(torch_step[1], ort_step[1])
            report["onnx"].update(parity="passed", parity_steps=parity_steps, version=ort.__version__)
            report["onnx"].update(measure(maker(ort_runner), args.warmup, args.steps, args.repeat))
    return report


def main():
    parser = create_parser()
    args = parser.parse_args()
    try:
        report = run(args)
    except (ValueError, KeyError, ImportError, OSError, RuntimeError) as e:
        parser.exit(2, f"{parser.prog}: {e}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
