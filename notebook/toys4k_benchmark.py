"""Run paired SAM3D inference and mesh evaluation from a Colab run manifest."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from statistics import mean


SURFACE_POINTS = 10_000
F_SCORE_THRESHOLD = 0.05
VOXEL_RESOLUTION = 32
BYTES_PER_MIB = 1024**2
PROGRESS_PREFIX = "BENCHMARK_PROGRESS "


def report_progress(mode, completed, total, sample=None):
    event = {"mode": mode, "completed": completed, "total": total, "sample": sample}
    print(PROGRESS_PREFIX + json.dumps(event), flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with tempfile.TemporaryDirectory(prefix=".write-", dir=path.parent) as staging:
        temporary_path = Path(staging) / path.name
        temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary_path.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def prepare_input(sample, max_image_side, hfer_path):
    import numpy as np
    from PIL import Image

    with Image.open(sample["image"]) as source:
        image = source.convert("RGB")
    with Image.open(sample["mask"]) as source:
        alpha = source.convert("RGBA").getchannel("A")
        mask = alpha if alpha.getextrema()[0] < 255 else source.convert("L")
    if image.size != mask.size:
        raise ValueError(f"Image and mask have different sizes: {sample['id']}")

    threshold = 1 if mask.getextrema()[1] <= 1 else 128
    mask = mask.point(lambda pixel: 255 if pixel >= threshold else 0)
    if max_image_side is not None:
        image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    if not mask.getbbox():
        raise ValueError(f"Empty mask: {sample['id']}")

    rgba = image.copy()
    rgba.putalpha(mask)
    rgba.save(hfer_path)
    return np.asarray(image), np.asarray(mask) > 0


def sample_dir(run_dir, mode, sample):
    return run_dir / mode / sample["id"]


def result_dir(run_dir, config, mode, sample):
    source = config.get("reference_run") if mode == "fast_int8" else None
    return sample_dir(Path(source).parent if source else run_dir, mode, sample)


def is_complete(directory, config):
    paths = [directory / "timing.json", directory / "splat-faster-0.glb"]
    if config["demo"]:
        paths.append(directory / "splat-faster-0.ply")
    if config.get("record_ss_pose"):
        paths.append(directory / "ss_pose.json")
    return all(path.is_file() and path.stat().st_size > 0 for path in paths)


def mode_is_complete(run_dir, config, mode, sample):
    directory = result_dir(run_dir, config, mode, sample)
    settings = config if directory == sample_dir(run_dir, mode, sample) else {**config, "record_ss_pose": False}
    return is_complete(directory, settings)


def sample_is_complete(run_dir, config, sample):
    return all(mode_is_complete(run_dir, config, mode, sample) for mode in config["modes"])


def next_batch(run_dir, config, batch_size):
    samples = config["samples"]
    if not samples:
        return None
    size = len(samples) if batch_size is None else batch_size
    for start in range(0, len(samples), size):
        stop = min(start + size, len(samples))
        if any(not sample_is_complete(run_dir, config, sample) for sample in samples[start:stop]):
            return start, stop
    return None


def run_batch(manifest, config, batch_size):
    run_dir = manifest.parent
    if config.get("reference_run"):
        missing = [sample["id"] for sample in config["samples"]
                   if not mode_is_complete(run_dir, config, "fast_int8", sample)]
        if missing:
            raise FileNotFoundError(f"Run INT8 nguồn còn thiếu kết quả của {len(missing)} mẫu, ví dụ {missing[:3]}")
        print(f"Dùng lại {len(config['samples'])} kết quả fast_int8 từ {config['reference_run']}.", flush=True)
    batch = next_batch(run_dir, config, batch_size)
    if batch is None:
        print(f"Đã có đủ kết quả cho {len(config['samples'])} mẫu trên Drive.")
        return

    start, stop = batch
    samples = config["samples"][start:stop]
    print(f"Chạy nhóm mẫu {start + 1}–{stop}/{len(config['samples'])}.", flush=True)
    for sample in samples:
        if not sample_is_complete(run_dir, config, sample):
            for key in sample.keys() - {"id"}:
                if not Path(sample[key]).is_file():
                    raise FileNotFoundError(f"{sample['id']} thiếu {key} tại {sample[key]}")

    for mode in config["modes"]:
        if mode == "fast_int8" and config.get("reference_run"):
            continue
        log_path = run_dir / mode / "inference.log"
        log_path.parent.mkdir(exist_ok=True)
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()), str(manifest),
            "run", "--mode", mode, "--sample-range", str(start), str(stop),
        ]
        with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as process:
            recent_log = deque(maxlen=25)
            for line in process.stdout:
                if line.startswith(PROGRESS_PREFIX):
                    print(line, end="", flush=True)
                    continue
                log.write(line)
                log.flush()
                recent_log.append(line)
            if process.wait():
                print("".join(recent_log), end="", flush=True)
                raise RuntimeError(f"Mode {mode} dừng. Xem {log_path} rồi chạy lại với cùng RUN_NAME.")


def timing_rows(run_dir, config):
    for mode in config["modes"]:
        for sample in config["samples"]:
            directory = result_dir(run_dir, config, mode, sample)
            if mode_is_complete(run_dir, config, mode, sample):
                yield read_json(directory / "timing.json")


def save_timings(run_dir, config):
    rows = list(timing_rows(run_dir, config))
    if rows:
        write_csv(run_dir / "timings.csv", rows)


def load_benchmark_inference(config, flags):
    import torch

    torch.hub.set_dir(config["hub_dir"])
    from infer import add_acceleration_arguments, load_inference

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tag", default=config["tag"])
    add_acceleration_arguments(parser)
    args = parser.parse_args(flags)
    inference = load_inference(args)
    inference.get_params(args)
    return inference, args


def run_mode(run_dir, config, mode, samples=None):
    if mode == "fast_int8" and config.get("reference_run"):
        raise ValueError("fast_int8 đã được lấy từ run nguồn. Dùng reference-pose để lấy riêng pose SS.")
    samples = config["samples"] if samples is None else samples
    pending = [sample for sample in samples if not is_complete(sample_dir(run_dir, mode, sample), config)]
    completed = len(samples) - len(pending)
    report_progress(mode, completed, len(samples))
    if not pending:
        print(f"{mode}: {len(samples)} mẫu đã có trên Drive.")
        return

    import torch

    hardware = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    hardware_path = run_dir / "inference_environment.json"
    if hardware_path.exists():
        if read_json(hardware_path) != hardware:
            raise RuntimeError("Run này dùng GPU hoặc phiên bản Torch/CUDA khác. Đặt RUN_NAME mới để đo tốc độ.")
    else:
        write_json(hardware_path, hardware)

    inference, args = load_benchmark_inference(config, config["modes"][mode])
    from infer import save_visual_ply
    from fft.fft2d import calculate_hfer_robust
    from sam3d_objects.model.ss_quantization import WeightOnlyLinear

    ss_generator = inference._pipeline.models["ss_generator"]
    ss_bytes = sum(tensor.numel() * tensor.element_size() for tensor in ss_generator.parameters())
    ss_bytes += sum(tensor.numel() * tensor.element_size() for tensor in ss_generator.buffers())
    quantized_layers = [layer for layer in ss_generator.modules() if isinstance(layer, WeightOnlyLinear)]
    config_metrics = {
        "ss_generator_mib": round(ss_bytes / BYTES_PER_MIB, 3),
        "ss_int8_layers": sum(layer.bits == 8 for layer in quantized_layers),
        "ss_int4_layers": sum(layer.bits == 4 for layer in quantized_layers),
    }
    if args.ss_weight_bits and not config_metrics[f"ss_int{args.ss_weight_bits}_layers"]:
        raise RuntimeError(f"SS INT{args.ss_weight_bits} was requested but no quantized layers are active")

    return_ss_pose = config.get("record_ss_pose", False)
    with tempfile.TemporaryDirectory() as scratch:
        hfer_path = Path(scratch) / "masked.png"
        if not config["demo"]:
            print(f"{mode}: warm-up trên {samples[0]['id']}.")
            image, mask = prepare_input(samples[0], config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            inference(image, mask, seed=config["seed"], return_ss_pose=return_ss_pose)
            torch.cuda.synchronize()

        for index, sample in enumerate(pending, 1):
            directory = sample_dir(run_dir, mode, sample)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "timing.json").unlink(missing_ok=True)
            (directory / "metrics.json").unlink(missing_ok=True)
            print(f"{mode} [{index}/{len(pending)} còn lại] {sample['id']}", flush=True)
            report_progress(mode, completed, len(samples), sample["id"])
            image, mask = prepare_input(sample, config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            started = time.perf_counter()
            output = inference(image, mask, seed=config["seed"], return_ss_pose=return_ss_pose)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak_allocated = torch.cuda.max_memory_allocated()

            with tempfile.TemporaryDirectory(prefix=".output-", dir=directory) as staging:
                glb = Path(staging) / "splat-faster-0.glb"
                output["glb"].export(glb)
                glb.replace(directory / glb.name)
                if config["demo"]:
                    ply = Path(staging) / "splat-faster-0.ply"
                    save_visual_ply(output["gs"], str(ply))
                    ply.replace(directory / ply.name)
            if return_ss_pose:
                save_ss_pose(directory, output)
            del output
            write_json(directory / "timing.json", {
                "sample_id": sample["id"], "mode": mode, "seed": config["seed"],
                "inference_seconds": round(seconds, 6),
                "pre_inference_allocated_mib": round(allocated_before / BYTES_PER_MIB, 3),
                "peak_inference_allocated_mib": round(peak_allocated / BYTES_PER_MIB, 3),
                **config_metrics,
            })
            completed += 1
            report_progress(mode, completed, len(samples))
            print(f"{mode} {sample['id']}: {seconds:.2f}s", flush=True)


def load_unit_mesh(path):
    import numpy as np
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Invalid or empty mesh: {path}")
    extent = max(mesh.extents)
    if not np.isfinite(extent) or extent <= 0 or mesh.area <= 0:
        raise ValueError(f"Degenerate mesh: {path}")
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1 / extent)
    return mesh


def align_points(predicted, target):
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from trimesh.registration import icp

    # Rank axis-aligned initial poses cheaply, then refine the best candidates.
    coarse = predicted[::10]
    target_tree = cKDTree(target)
    rotations = Rotation.create_group("O").as_matrix()
    ranked = sorted(rotations, key=lambda rotation: target_tree.query(coarse @ rotation.T)[0].mean())
    candidates = []
    for rotation in ranked[:3]:
        initial = np.eye(4)
        initial[:3, :3] = rotation
        matrix, _, cost = icp(coarse, target, initial=initial, scale=False, reflection=False, max_iterations=30)
        candidates.append((cost, matrix))
    _, best_matrix = min(candidates, key=lambda candidate: candidate[0])
    return best_matrix, target_tree


def voxel_iou(predicted, target):
    import numpy as np

    lower = np.minimum(predicted.bounds[0], target.bounds[0])
    upper = np.maximum(predicted.bounds[1], target.bounds[1])
    pitch = (upper - lower).max() * (1 + 1e-6) / VOXEL_RESOLUTION
    origin = (lower + upper) / 2 - pitch * (VOXEL_RESOLUTION - 1) / 2

    def occupancy(mesh):
        mesh = mesh.copy()
        mesh.apply_translation(-origin)
        points = mesh.voxelized(pitch=pitch).fill().points
        indices = np.rint(points / pitch).astype(int)
        valid = ((indices >= 0) & (indices < VOXEL_RESOLUTION)).all(axis=1)
        grid = np.zeros((VOXEL_RESOLUTION,) * 3, dtype=bool)
        grid[tuple(indices[valid].T)] = True
        return grid

    pred_grid, target_grid = occupancy(predicted), occupancy(target)
    union = np.count_nonzero(pred_grid | target_grid)
    if not union:
        raise ValueError("No occupied voxels in either mesh")
    return np.count_nonzero(pred_grid & target_grid) / union


def score_mesh(predicted_path, target_mesh, target_points, seed):
    from scipy.spatial import cKDTree
    from trimesh.sample import sample_surface
    from trimesh.transformations import transform_points

    predicted = load_unit_mesh(predicted_path)
    source_points, _ = sample_surface(predicted, SURFACE_POINTS, seed=seed)
    matrix, target_tree = align_points(source_points, target_points)
    source_points = transform_points(source_points, matrix)
    predicted.apply_transform(matrix)
    forward = target_tree.query(source_points)[0]
    backward = cKDTree(source_points).query(target_points)[0]
    precision = (forward <= F_SCORE_THRESHOLD).mean()
    recall = (backward <= F_SCORE_THRESHOLD).mean()
    f_score = 200 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "chamfer_distance": float((forward**2).mean() + (backward**2).mean()),
        "f1_at_0_05": float(f_score),
        "volumetric_iou": float(voxel_iou(predicted, target_mesh)),
    }


def pose_drift(pose, reference):
    import numpy as np

    q, q_ref = (np.asarray(record["rotation"], dtype=float).reshape(4) for record in (pose, reference))
    norms = np.array([np.linalg.norm(q), np.linalg.norm(q_ref)])
    rotation_deg = None
    if np.isfinite(norms).all() and (norms > 0).all():
        q, q_ref = q / norms[0], q_ref / norms[1]
        # q and -q are the same rotation. atan2 stays stable near zero drift.
        d1, d2 = sorted((np.linalg.norm(q - q_ref), np.linalg.norm(q + q_ref)))
        rotation_deg = float(np.degrees(4 * np.arctan2(d1, d2)))
    translation_l2 = np.linalg.norm(np.asarray(pose["translation"]) - reference["translation"])
    scale_ref = np.asarray(reference["scale"], dtype=float)
    scale_relative = 100 * np.mean(np.abs(np.asarray(pose["scale"]) - scale_ref) / np.maximum(np.abs(scale_ref), 1e-8))
    return {
        "ss_rotation_drift_deg": rotation_deg,
        "ss_translation_drift_l2": float(translation_l2) if np.isfinite(translation_l2) else None,
        "ss_scale_drift_pct": float(scale_relative) if np.isfinite(scale_relative) else None,
    }


def save_ss_pose(directory, output):
    write_json(directory / "ss_pose.json", {
        name: value.cpu().reshape(-1).tolist() for name, value in output["ss_pose"].items()
    })


def collect_reference_poses(run_dir, config, limit):
    selected = config["samples"][:limit]
    pending = [sample for sample in selected
               if not (sample_dir(run_dir, "fast_int8", sample) / "ss_pose.json").is_file()]
    if not pending:
        print(f"Đã có {len(selected)} pose SS tham chiếu trên Drive.")
        return
    inference, _ = load_benchmark_inference(config, config["modes"]["fast_int8"])
    from fft.fft2d import calculate_hfer_robust

    with tempfile.TemporaryDirectory() as scratch:
        hfer_path = Path(scratch) / "masked.png"
        for index, sample in enumerate(pending, 1):
            print(f"Pose SS INT8 [{index}/{len(pending)} còn lại] {sample['id']}", flush=True)
            image, mask = prepare_input(sample, config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            output = inference(image, mask, seed=config["seed"], stage1_only=True, return_ss_pose=True)
            directory = sample_dir(run_dir, "fast_int8", sample)
            directory.mkdir(parents=True, exist_ok=True)
            save_ss_pose(directory, output)
            del output


def evaluate(run_dir, config):
    complete = [sample for sample in config["samples"] if sample_is_complete(run_dir, config, sample)]
    if not complete:
        raise RuntimeError("Chưa có mẫu nào hoàn tất tất cả cấu hình. Hãy chạy cell 5.")
    print(f"Tổng hợp {len(complete)}/{len(config['samples'])} mẫu đã hoàn tất.", flush=True)

    from trimesh.sample import sample_surface

    rows = []
    for index, sample in enumerate(complete, 1):
        paths = []
        for mode in config["modes"]:
            results = result_dir(run_dir, config, mode, sample)
            metrics = results / "metrics.json"
            if not metrics.is_file():
                metrics = sample_dir(run_dir, mode, sample) / "metrics.json"
            paths.append((mode, results, metrics))
        if any(not metrics.is_file() for _, _, metrics in paths):
            target_mesh = load_unit_mesh(sample["mesh"])
            target_points, _ = sample_surface(target_mesh, SURFACE_POINTS, seed=config["seed"])
            print(f"Scoring [{index}/{len(complete)}] {sample['id']}", flush=True)
            for _, results, metrics in paths:
                if not metrics.is_file():
                    values = score_mesh(results / "splat-faster-0.glb", target_mesh, target_points, config["seed"])
                    metrics.parent.mkdir(parents=True, exist_ok=True)
                    write_json(metrics, values)
        reference_pose = None
        if config.get("record_ss_pose"):
            path = sample_dir(run_dir, "fast_int8", sample) / "ss_pose.json"
            if path.is_file():
                reference_pose = read_json(path)
        for mode, results, metrics in paths:
            row = {**read_json(results / "timing.json"), **read_json(metrics)}
            if config.get("record_ss_pose"):
                row.update(ss_rotation_drift_deg=None, ss_translation_drift_l2=None, ss_scale_drift_pct=None)
                if reference_pose is not None:
                    pose = read_json(sample_dir(run_dir, mode, sample) / "ss_pose.json")
                    row.update(pose_drift(pose, reference_pose))
            rows.append(row)

    write_csv(run_dir / "metrics_per_sample.csv", rows)
    same_environment = True
    if config.get("reference_run"):
        source_info = Path(config["reference_run"]).parent / "inference_environment.json"
        current_info = run_dir / "inference_environment.json"
        same_environment = source_info.is_file() and current_info.is_file() and read_json(source_info) == read_json(current_info)
        if not same_environment:
            print("GPU hoặc môi trường của hai run khác nhau hoặc thiếu thông tin. Bỏ tỷ lệ tốc độ và chênh lệch VRAM giữa run.")
    summary = summarize_metrics(rows, config["modes"], same_environment)
    write_csv(run_dir / "summary.csv", summary)
    print((run_dir / "summary.csv").read_text(encoding="utf-8"))


def summarize_metrics(rows, modes, same_environment=True):
    averages = {}
    for mode in modes:
        group = [row for row in rows if row["mode"] == mode]
        averages[mode] = {"samples": len(group)}
        for key in (
            "inference_seconds", "chamfer_distance", "f1_at_0_05", "volumetric_iou",
            "pre_inference_allocated_mib", "peak_inference_allocated_mib",
            "ss_generator_mib", "ss_int8_layers", "ss_int4_layers",
            "ss_rotation_drift_deg", "ss_translation_drift_l2", "ss_scale_drift_pct",
        ):
            if all(key in row for row in group):
                valid = [row[key] for row in group if row[key] is not None]
                averages[mode][key] = mean(valid) if valid else None
                if key.endswith(("_drift_deg", "_drift_l2", "_drift_pct")):
                    averages[mode][key + "_valid_samples"] = len(valid)
        if "peak_inference_allocated_mib" in averages[mode]:
            averages[mode]["max_inference_allocated_mib"] = max(
                row["peak_inference_allocated_mib"] for row in group
            )

    summary = []
    for mode, values in averages.items():
        reference_mode = {
            "baseline_int8": "baseline", "fast_int8": "fast" if "fast" in averages else "fast_int8",
            "fast_int4": "fast_int8",
        }.get(mode, "baseline")
        reference = averages.get(reference_mode, {})
        baseline_seconds = averages.get("baseline", {}).get("inference_seconds")
        peak_key = "peak_inference_allocated_mib"
        comparable = same_environment or reference_mode == mode
        summary.append({
            "mode": mode, **values,
            "speedup_vs_baseline": baseline_seconds / values["inference_seconds"] if baseline_seconds else "",
            "reference_mode": reference_mode if reference else "",
            "speedup_vs_reference": reference["inference_seconds"] / values["inference_seconds"] if reference and comparable else "",
            "peak_mib_delta_vs_reference": values[peak_key] - reference[peak_key]
            if comparable and peak_key in values and peak_key in reference else "",
        })
    return summary


def profile_ss(run_dir, config, sample_count):
    flags = [flag for flag in config["modes"]["fast_int8"] if flag != "--ss-int8"]
    inference, _ = load_benchmark_inference(config, flags)
    from fft.fft2d import calculate_hfer_robust
    from ss_activation_profile import SSActivationProfile

    samples = config["samples"]
    count = min(sample_count, len(samples))
    selected = [samples[index * len(samples) // count] for index in range(count)]
    generator = inference._pipeline.models["ss_generator"]
    with tempfile.TemporaryDirectory() as scratch, SSActivationProfile(generator) as profile:
        hfer_path = Path(scratch) / "masked.png"
        for sample in selected:
            print(f"Đang lấy thống kê SS: {sample['id']}", flush=True)
            image, mask = prepare_input(sample, config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            inference(image, mask, seed=config["seed"], stage1_only=True)

    rows = sorted(profile.rows(), key=lambda row: row.get("input_max_over_rms") or 0, reverse=True)
    write_csv(run_dir / "ss_activation_profile.csv", rows)
    write_json(run_dir / "ss_activation_profile_samples.json", [sample["id"] for sample in selected])
    print(f"Đã ghi {len(rows)} lớp vào {run_dir / 'ss_activation_profile.csv'}")
    for row in rows[:5]:
        print(row["layer"], "input max/RMS:", row.get("input_max_over_rms"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("action", choices=("batch", "run", "evaluate", "profile-ss", "reference-pose"))
    parser.add_argument("--mode")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sample-range", nargs=2, type=int, metavar=("START", "STOP"))
    parser.add_argument("--profile-samples", type=int, default=3)
    parser.add_argument("--pose-samples", type=int)
    args = parser.parse_args()
    config = read_json(args.manifest)
    run_dir = args.manifest.parent
    if args.action == "batch":
        if args.batch_size is not None and args.batch_size < 1:
            parser.error("--batch-size must be positive")
        run_batch(args.manifest, config, args.batch_size)
        save_timings(run_dir, config)
    elif args.action == "run":
        if args.mode not in config["modes"]:
            parser.error("--mode must be enabled in the run manifest")
        samples = config["samples"]
        if args.sample_range is not None:
            start, stop = args.sample_range
            if not 0 <= start < stop <= len(samples):
                parser.error("--sample-range must specify a nonempty slice of the run manifest")
            samples = samples[start:stop]
        run_mode(run_dir, config, args.mode, samples)
        if args.sample_range is None:
            save_timings(run_dir, config)
    elif args.action == "reference-pose":
        if not config.get("reference_run") or (args.pose_samples is not None and args.pose_samples < 1):
            parser.error("reference-pose requires a saved INT8 run and a positive --pose-samples if specified")
        collect_reference_poses(run_dir, config, args.pose_samples)
    elif args.action == "profile-ss":
        if args.profile_samples < 1 or not config["samples"] or "fast_int8" not in config["modes"]:
            parser.error("profile-ss requires fast_int8, a nonempty manifest and a positive --profile-samples")
        profile_ss(run_dir, config, args.profile_samples)
    else:
        if config["demo"]:
            parser.error("Mesh evaluation requires a Toys4K run with ground-truth meshes")
        evaluate(run_dir, config)


if __name__ == "__main__":
    main()
