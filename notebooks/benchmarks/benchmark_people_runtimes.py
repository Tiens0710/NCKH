"""Measure three GPU runtimes for the same verified People checkpoint."""

from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
import tensorrt
import torch
from rfdetr import RFDETR
from rfdetr.export._runtime.decode import decode_detections
from rfdetr.export._runtime.preprocess import preprocess_to_nchw
from rfdetr.export._tensorrt.exporter import TensorRTConfig, TensorRTExporter
from rfdetr.export._tensorrt.inference import TRTInference

CHECKPOINT_HASH = "4b3785a3b40f91e7d5936391f84a2659090c4199d11c4fd7f25fd37b2d74740a"
RUN = "20261216-133533-2e2bed"
SIZE = 576
CONFIDENCE = .50
IOU = .50
STRIDE = 5
LIMIT = 90
WARMUP = 10
ROUNDS = 5
OUTPUTS = ("dets", "labels")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_frames(path):
    # Decode and preprocess once. Every runtime receives exactly these tensors.
    cap = cv2.VideoCapture(str(path))
    samples = []
    try:
        index = 0
        while len(samples) < LIMIT:
            ok, frame = cap.read()
            if not ok:
                break
            if index % STRIDE == 0:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                samples.append((index, image.size, preprocess_to_nchw(image, SIZE, SIZE)))
            index += 1
    finally:
        cap.release()
    if len(samples) < WARMUP:
        raise RuntimeError("Not enough decoded frames for the benchmark")
    return samples


def decode(raw, size, topk):
    boxes, logits = raw
    result = decode_detections(boxes[0].astype(np.float32), logits[0].astype(np.float32),
                               size, threshold=float(np.nextafter(np.float32(CONFIDENCE), np.float32(0))),
                               num_select=topk, background_class_id=None)
    person = (result.class_id == 0) & (result.confidence >= CONFIDENCE)
    return np.column_stack((result.xyxy[person], result.confidence[person]))


def agree(reference, observed):
    """One-to-one box agreement against PyTorch predictions, without ground truth."""
    available = set(range(len(reference)))
    matches, score_errors = [], []
    for row in observed:
        ids = sorted(available)
        if not ids:
            break
        boxes = reference[ids, :4]
        intersection = np.maximum(0, np.minimum(boxes[:, 2:], row[2:4])
                                  - np.maximum(boxes[:, :2], row[:2])).prod(axis=1)
        union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + (row[2:4] - row[:2]).prod() - intersection
        values = intersection / np.maximum(union, 1e-9)
        best = int(values.argmax())
        if values[best] >= IOU:
            match = ids[best]
            available.remove(match)
            matches.append(float(values[best]))
            score_errors.append(float(abs(row[4] - reference[match, 4])))
    return {"matched": len(matches), "pytorch_only": len(reference) - len(matches),
            "runtime_only": len(observed) - len(matches), "iou": matches, "score_abs_error": score_errors}


def benchmark(methods, frames, topk):
    latency = {name: [[] for _ in range(ROUNDS)] for name in methods}
    predictions = {name: {} for name in methods}
    names = list(methods)
    for predict in methods.values():
        for _, _, tensor in frames[:WARMUP]:
            predict(tensor)
    for run in range(ROUNDS):
        order = names[run % len(names):] + names[:run % len(names)]
        for name in order:
            for index, size, tensor in frames:
                torch.cuda.synchronize()
                start = perf_counter()
                raw = methods[name](tensor)
                rows = decode(raw, size, topk)
                torch.cuda.synchronize()
                latency[name][run].append((perf_counter() - start) * 1000)
                if run == 0:
                    predictions[name][index] = rows
    results = {}
    for name, runs in latency.items():
        values = np.array(runs)
        median = float(np.median(values))
        results[name] = {
            "p50_ms": median, "p95_ms": float(np.percentile(values, 95)),
            "fps": float(1000 / values.mean()), "round_ms_per_frame": runs,
        }
    for name, rows in predictions.items():
        results[name]["speedup_p50"] = results["pytorch_fp32"]["p50_ms"] / results[name]["p50_ms"]
        results[name]["parity_by_frame"] = {
            i: agree(predictions["pytorch_fp32"][i], row) for i, row in rows.items()
        }
    return results


def main():
    if version("rfdetr") != "1.11.2" or not torch.cuda.is_available():
        raise RuntimeError("Use RF-DETR 1.11.2 and an enabled Kaggle CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    inputs = Path("/kaggle/input")
    paths = list(inputs.glob(f"**/prw-pdestre-runs/{RUN}/finetune/checkpoint_best_total.pth"))
    if len(paths) != 1 or digest(paths[0]) != CHECKPOINT_HASH:
        raise RuntimeError("Attach the exact PRW + P-DESTRE People checkpoint")
    clips = [p for p in inputs.rglob("CAM-1-raw.mp4") if (p.parent / "ATTRIBUTION.json").is_file()
             and (p.parent / "tracks.json").is_file()]
    if len(clips) != 1:
        raise RuntimeError("Attach the P-DESTRE campus PAR clip input")

    out = Path("/kaggle/working/people-runtime-benchmark")
    out.mkdir(parents=True, exist_ok=False)
    frames = read_frames(clips[0])
    model = RFDETR.from_checkpoint(paths[0], device="cuda", resolution=SIZE)
    if model.class_names != ["person"] or Path(model.model_config.pretrain_weights).resolve() != paths[0].resolve():
        raise RuntimeError("Loaded model does not match the one-class People checkpoint")
    onnx = Path(model.export(output_dir=str(out), shape=(SIZE, SIZE), batch_size=1,
                             dynamic_batch=False, format="onnx"))
    if onnx.suffix != ".onnx" or not onnx.is_file():
        raise RuntimeError("Missing ONNX export")
    engine = Path(TensorRTExporter(TensorRTConfig(output_dir=out, fp16=True)).build_engine(str(onnx)))
    if not engine.name.endswith("_fp16.trt") or not engine.is_file():
        raise RuntimeError("TensorRT did not produce the requested FP16 engine")

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CUDA provider unavailable")
    providers = [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(out / "onnx-provider-profile")
    probe = ort.InferenceSession(str(onnx), sess_options=options, providers=providers)
    if probe.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime could not initialize CUDA")
    probe.disable_fallback()
    probe.run(list(OUTPUTS), {probe.get_inputs()[0].name: frames[0][2]})
    events = json.loads(Path(probe.end_profiling()).read_text(encoding="utf-8"))
    del probe
    node_providers = [event.get("args", {}).get("provider") for event in events if event.get("cat") == "Node"]
    ort_nodes = {name: node_providers.count(name) for name in ("CUDAExecutionProvider", "CPUExecutionProvider")}
    if not ort_nodes["CUDAExecutionProvider"]:
        raise RuntimeError("ONNX Runtime did not execute any nodes on CUDA")
    session = ort.InferenceSession(str(onnx), providers=providers)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime could not initialize CUDA")
    session.disable_fallback()
    input_name = session.get_inputs()[0].name
    trt = TRTInference(str(engine), device="cuda:0", sync_mode=True)
    if set(trt.output_names) != set(OUTPUTS):
        raise RuntimeError("Unexpected TensorRT output names")
    topk = model.model_config.num_select
    model.inference(compile=False, dtype=torch.float32, inplace=True)
    native = model.model.inference_model
    if native is None:
        raise RuntimeError("Could not prepare the PyTorch inference model")

    @torch.inference_mode()
    def pytorch(tensor):
        raw = native(torch.from_numpy(tensor).to("cuda"))
        outputs = (raw["pred_boxes"], raw["pred_logits"]) if isinstance(raw, dict) else raw
        return tuple(x.detach().cpu().numpy() for x in outputs)

    @torch.inference_mode()
    def tensor_rt(tensor):
        raw = trt({trt.input_names[0]: torch.from_numpy(tensor).to("cuda")})
        return tuple(raw[name].cpu().numpy() for name in OUTPUTS)

    methods = {"pytorch_fp32": pytorch,
               "onnx_cuda_fp32": lambda tensor: session.run(list(OUTPUTS), {input_name: tensor}),
               "tensorrt_fp16": tensor_rt}
    results = benchmark(methods, frames, topk)
    report = {
        "scope": "People detector: preprocessed host tensor to decoded boxes; excludes export, video decode and worker",
        "checkpoint": {"run": RUN, "name": paths[0].name, "sha256": CHECKPOINT_HASH},
        "artifacts": {p.name: digest(p) for p in (onnx, engine)},
        "versions": {"rfdetr": version("rfdetr"), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "onnxruntime": ort.__version__, "tensorrt": tensorrt.__version__},
        "gpu": torch.cuda.get_device_name(0), "clip": clips[0].name, "clip_sha256": digest(clips[0]),
        "stride": STRIDE, "frame_indices": [r[0] for r in frames], "shape": [1, 3, SIZE, SIZE],
        "confidence": CONFIDENCE, "parity_iou": IOU, "warmup_frames": WARMUP, "rounds": ROUNDS,
        "onnx_node_calls_by_provider": ort_nodes,
        "results": results,
    }
    (out / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fig, ax = plt.subplots(layout="constrained")
    x = np.arange(len(results))
    for field, offset in (("p50_ms", -.18), ("p95_ms", .18)):
        bars = ax.bar(x + offset, [item[field] for item in results.values()], .34, label=field[:-3])
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set(xticks=x, xticklabels=list(results), ylabel="Milliseconds per frame", title="RF-DETR People, GPU batch 1")
    ax.legend()
    ax.margins(y=.15)
    fig.savefig(out / "runtime-comparison.png", dpi=160)
    plt.close(fig)
    print(out / "benchmark.json")


if __name__ == "__main__":
    main()
