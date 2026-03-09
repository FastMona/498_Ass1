import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn as nn
import numpy as np
import json
import sys
import atexit
import time
from pathlib import Path
from datetime import datetime

from data import (
    DATA_PARAMS,
    generate_interlocked_region_data,
    plot_three_datasets,
    plot_three_datasets_with_fp_fn,
)
from MLPx5 import (
    MLP,
    MLP_ARCHITECTURES,
    MLP_PARAMS,
    get_best_device,
    prepare_data,
    train_model as train_mlp_model,
    evaluate_model as evaluate_mlp_model,
    predict as predict_mlp,
    confusion_counts as confusion_counts_mlp,
)
from CPNx5 import (
    CPN,
    CPN_ARCHITECTURES,
    CPN_PARAMS,
    CPN_MODE_SHORT,
    train_model as train_cpn_model,
    evaluate_model as evaluate_cpn_model,
    predict as predict_cpn,
    confusion_counts as confusion_counts_cpn,
)


DATA_CACHE_PATH = Path("saved_datasets.json")
TRAINING_CACHE_PATH = Path("saved_trainingsets.json")
MC_BASE_SEED = 42
TERMINAL_LOG_PATH = Path("terminal_out.txt")
APP_FIG_SIZE = (14, 5)
_ORIGINAL_INPUT = input


def _interactive_console_input(prompt=""):
    """Keep GUI windows responsive while waiting for console input on Windows."""
    if sys.platform != "win32" or not sys.stdin.isatty() or not plt.get_fignums():
        return _ORIGINAL_INPUT(prompt)

    try:
        import msvcrt
    except ImportError:
        return _ORIGINAL_INPUT(prompt)

    sys.stdout.write(prompt)
    sys.stdout.flush()
    buffer = []

    while True:
        # Pump matplotlib GUI events so windows do not freeze during input.
        try:
            plt.pause(0.05)
        except Exception:
            time.sleep(0.05)

        if not msvcrt.kbhit():
            continue

        ch = msvcrt.getwch()
        if ch in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(buffer)
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\b", "\x7f"):
            if buffer:
                buffer.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
            continue

        # Ignore special key prefixes (arrows, function keys, etc.).
        if ch in ("\x00", "\xe0"):
            _ = msvcrt.getwch()
            continue

        buffer.append(ch)
        sys.stdout.write(ch)
        sys.stdout.flush()


# Use the default terminal input because some VS Code terminal hosts do not
# cooperate with low-level msvcrt reads, which can make the prompt unresponsive.
input = _ORIGINAL_INPUT


class _TeeTextStream:
    """Mirror writes to both the original stream and a log file stream."""

    def __init__(self, original_stream, log_stream):
        self._original_stream = original_stream
        self._log_stream = log_stream

    def write(self, text):
        written_original = self._original_stream.write(text)
        self._log_stream.write(text)
        return written_original

    def flush(self):
        self._original_stream.flush()
        self._log_stream.flush()

    @property
    def encoding(self):
        return getattr(self._original_stream, "encoding", "utf-8")

    def isatty(self):
        return bool(getattr(self._original_stream, "isatty", lambda: False)())


def install_terminal_output_logger(log_path=TERMINAL_LOG_PATH):
    """Redirect stdout/stderr to both console and a workspace log file."""
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = open(log_path, mode="a", encoding="utf-8")

    if log_path.exists() and log_path.stat().st_size > 0:
        log_file.write("\n")

    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    command_text = " ".join(sys.argv) if sys.argv else "python"
    log_file.write(f"Run started: {run_timestamp}\n")
    log_file.write(f"Command: {command_text}\n")
    log_file.write("-" * 60 + "\n")
    log_file.flush()

    sys.stdout = _TeeTextStream(original_stdout, log_file)
    sys.stderr = _TeeTextStream(original_stderr, log_file)

    def _cleanup():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

    atexit.register(_cleanup)
    return log_path

ALL_ARCHITECTURES = {
    **MLP_ARCHITECTURES,
    **CPN_ARCHITECTURES,
}


def _is_cpn_architecture(model_name):
    return model_name in CPN_ARCHITECTURES


def _format_architecture(model_name):
    return _format_architecture_with_mode(model_name, None)


def _format_architecture_with_mode(model_name, cpn_input_mode=None):
    if _is_cpn_architecture(model_name):
        arch = CPN_ARCHITECTURES.get(model_name, {})
        canonical = cpn_input_mode or arch.get('input_mode', '?')
        short = CPN_MODE_SHORT.get(canonical, canonical)
        return f"[{arch.get('n_kohonen', '?')}, {arch.get('n_grossberg', arch.get('n_kohonen', '?'))}, {short}]"
    return str(MLP_ARCHITECTURES.get(model_name, []))


def _build_model(model_name, arch_config, activation):
    if _is_cpn_architecture(model_name):
        n_k = int(arch_config.get("n_kohonen", 100))
        return CPN(
            n_kohonen=n_k,
            n_grossberg=int(arch_config.get("n_grossberg", n_k)),
            input_size=int(CPN_PARAMS.get("input_size", 2)),
            output_size=int(CPN_PARAMS.get("output_size", 1)),
            input_mode=str(arch_config.get("input_mode", CPN_PARAMS.get("input_mode", "augmented_unit_sphere"))),
        )
    return MLP(arch_config, activation=activation)


def _train_any_model(
    model_name,
    model,
    train_loader,
    val_loader,
    test_loader,
    epochs,
    lr,
    patience,
    verbose,
    optimizer_type,
    cpn_K_epoch_ratio=None,
    cpn_auto_threshold=False,
    cpn_fixed_threshold=None,
):
    if _is_cpn_architecture(model_name):
        return train_cpn_model(
            model,
            train_loader,
            val_loader,
            test_loader,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
            K_epoch_ratio=cpn_K_epoch_ratio,
            auto_threshold=cpn_auto_threshold,
            fixed_threshold=cpn_fixed_threshold,
        )
    return train_mlp_model(
        model,
        train_loader,
        val_loader,
        test_loader,
        epochs=epochs,
        lr=lr,
        patience=patience,
        verbose=verbose,
        optimizer_type=optimizer_type,
    )


def _evaluate_any_model(model_name, model, test_loader):
    if _is_cpn_architecture(model_name):
        return evaluate_cpn_model(model, test_loader)
    return evaluate_mlp_model(model, test_loader)


def _predict_any_model(model_name, model, x, y):
    if _is_cpn_architecture(model_name):
        return predict_cpn(model, x, y)
    return predict_mlp(model, x, y)


def _confusion_any_model(model_name, model, test_loader):
    if _is_cpn_architecture(model_name):
        return confusion_counts_cpn(model, test_loader)
    return confusion_counts_mlp(model, test_loader)


def _generate_datasets(data_params, active_dataset):
    sampling_method = data_params.get("sampling_method", "ALL")
    dataset_storage = {}

    if sampling_method == "ALL":
        result = generate_interlocked_region_data(
            n=data_params["n"],
            noise_std=data_params["noise_std"],
            seed=data_params["seed"],
            sampling_method="ALL",
            plot=False
        )
        dataset_storage["RND"] = result[0]
        dataset_storage["CTR"] = result[1]
        dataset_storage["EDGE"] = result[2]
        if active_dataset not in dataset_storage:
            active_dataset = "RND"
        data_points = dataset_storage[active_dataset]
    else:
        data_points = generate_interlocked_region_data(**data_params)
        dataset_storage[sampling_method] = data_points
        active_dataset = sampling_method

    return dataset_storage, active_dataset, data_points, sampling_method


def _init_dataloaders(dataset_storage, batch_size=32, test_split=0.2, val_split=0.2):
    train_loaders = {}
    val_loaders = {}
    test_loaders = {}
    trained_models = {}
    train_histories = {}

    for ds_name in dataset_storage.keys():
        if not dataset_storage[ds_name]:
            train_loaders[ds_name] = None
            val_loaders[ds_name] = None
            test_loaders[ds_name] = None
        else:
            train_loaders[ds_name], val_loaders[ds_name], test_loaders[ds_name] = prepare_data(
                dataset_storage[ds_name], test_split=test_split, val_split=val_split, batch_size=batch_size
            )
        trained_models[ds_name] = {}
        train_histories[ds_name] = {}

    return train_loaders, val_loaders, test_loaders, trained_models, train_histories


def _collect_fp_fn_points(model_name, model, test_loader):
    model.eval()
    fp_points = []
    fn_points = []
    threshold = float(getattr(model, "decision_threshold", 0.5)) if _is_cpn_architecture(model_name) else 0.5
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            outputs = model(x_batch)
            if _is_cpn_architecture(model_name):
                probs = outputs
            else:
                probs = torch.sigmoid(outputs)
            predicted = (probs > threshold).float()
            fp_mask = (predicted == 1) & (y_batch == 0)
            fn_mask = (predicted == 0) & (y_batch == 1)

            if fp_mask.any():
                fp_xy = x_batch[fp_mask.view(-1)]
                if fp_xy.ndim == 1:
                    fp_xy = fp_xy.unsqueeze(0)
                fp_points.extend([(float(x), float(y)) for x, y in fp_xy.tolist()])
            if fn_mask.any():
                fn_xy = x_batch[fn_mask.view(-1)]
                if fn_xy.ndim == 1:
                    fn_xy = fn_xy.unsqueeze(0)
                fn_points.extend([(float(x), float(y)) for x, y in fn_xy.tolist()])
    return fp_points, fn_points


def _print_point_list(label, points, limit):
    print(f"{label} (showing {min(limit, len(points))} of {len(points)}):")
    if not points:
        print("  (none)")
        return
    for x, y in points[:limit]:
        print(f"  ({x:.4f}, {y:.4f})")


def _read_int(prompt, default, min_value=1):
    value_str = input(prompt).strip()
    if not value_str:
        return default
    try:
        value = int(value_str)
        if value < min_value:
            raise ValueError
        return value
    except ValueError:
        print(f"Invalid value. Using default {default}.")
        return default


def _read_float(prompt, default, min_value=1e-12):
    value_str = input(prompt).strip()
    if not value_str:
        return default
    try:
        value = float(value_str)
        if value < min_value:
            raise ValueError
        return value
    except ValueError:
        print(f"Invalid value. Using default {default}.")
        return default


def _read_ratio(prompt, default):
    value_str = input(prompt).strip()
    if not value_str:
        return default
    try:
        value = float(value_str)
        if value <= 0.0 or value >= 1.0:
            raise ValueError
        return value
    except ValueError:
        print(f"Invalid value. Using default {default}.")
        return default


def _read_threshold(prompt, default):
    value_str = input(prompt).strip()
    if not value_str:
        return default
    try:
        value = float(value_str)
        if value < 0.0 or value > 1.0:
            raise ValueError
        return value
    except ValueError:
        print(f"Invalid value. Using default {default}.")
        return default


def _split_percentages(split_params):
    test_pct = split_params["test_split"] * 100
    val_pct = split_params["val_split"] * (1 - split_params["test_split"]) * 100
    train_pct = 100 - test_pct - val_pct
    return train_pct, val_pct, test_pct


def _compute_prsf1(tn, fp, fn, tp):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, specificity, f1


def _mean_std_ci(values):
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(arr.size) if arr.size > 1 else 0.0
    return mean, std, float(ci95)


def _select_architectures():
    print("Available architectures:")
    for i, (name, _arch) in enumerate(ALL_ARCHITECTURES.items(), 1):
        print(f"  {i}. {name}: {_format_architecture(name)}")

    train_choice = input("\nSelect architectures (default 'all', or '1', '1,2,3'): ").strip().lower()
    if train_choice == "all" or train_choice == "":
        return list(ALL_ARCHITECTURES.items())

    try:
        indices = [int(x.strip()) - 1 for x in train_choice.split(",")]
        return [
            (name, arch) for i, (name, arch) in enumerate(ALL_ARCHITECTURES.items())
            if i in indices
        ]
    except (ValueError, IndexError):
        print("Invalid input. Using all architectures.")
        return list(ALL_ARCHITECTURES.items())


def _select_datasets(dataset_storage, prompt_text="Select dataset(s) [RND, CTR, EDGE] (default ALL): "):
    available = [name for name in ("RND", "CTR", "EDGE") if name in dataset_storage]
    if not available:
        return []

    selection = input(prompt_text).strip().upper()
    if not selection or selection == "ALL":
        return available

    chosen = [part.strip() for part in selection.split(",") if part.strip()]
    valid = [name for name in chosen if name in available]
    if not valid:
        print("Invalid dataset selection. Using ALL.")
        return available

    deduped = []
    for name in valid:
        if name not in deduped:
            deduped.append(name)
    return deduped


def _print_training_time_summary(train_histories, dataset_storage, points_per_cat):
    ordered_datasets = [name for name in ("RND", "CTR", "EDGE") if name in dataset_storage]
    if not ordered_datasets or not any(train_histories.get(ds) for ds in ordered_datasets):
        print("\nNo training time data available. Train models first (option 3).")
        return

    print("\n" + "="*60)
    print(f"TRAINING TIME SUMMARY - {points_per_cat} POINTS PER CAT")
    print("="*60)

    model_names = [
        name for name in ALL_ARCHITECTURES.keys()
        if any(name in train_histories.get(ds, {}) for ds in ordered_datasets)
    ]
    if not model_names:
        print("No recorded training times found.")
        return

    model_col_width = 34
    time_col_width = 10
    header_parts = [f"{'Model (arch)':{model_col_width}s}"]
    for ds_name in ordered_datasets:
        header_parts.append(f"{ds_name} s".center(time_col_width))
    header_parts.append("avg s".center(time_col_width))
    header_line = " | ".join(header_parts)
    print(header_line)
    print("-" * len(header_line))

    for model_name in model_names:
        arch = _format_architecture(model_name)
        label = f"{model_name} {arch}"
        if len(label) > model_col_width:
            label = label[:model_col_width - 3] + "..."
        row_parts = [f"{label:{model_col_width}s}"]
        times = []
        for ds_name in ordered_datasets:
            time_s = train_histories.get(ds_name, {}).get(model_name, {}).get("train_time_s")
            if time_s is None:
                row_parts.append(f"{'--':>9s}")
            else:
                row_parts.append(f"{time_s:9.2f}")
                times.append(time_s)
        avg_time = sum(times) / len(times) if times else None
        row_parts.append(f"{avg_time:9.2f}" if avg_time is not None else f"{'--':>9s}")
        print(" | ".join(row_parts))

    print("\nTraining time summary is included in terminal_out.txt")


def _save_dataset_cache(dataset_storage, active_dataset, sampling_method, data_params):
    payload = {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_storage": {
            ds_name: [[float(x), float(y), int(label)] for x, y, label in ds_data]
            for ds_name, ds_data in dataset_storage.items()
        },
        "active_dataset": active_dataset,
        "sampling_method": sampling_method,
        "data_params": {
            key: data_params.get(key)
            for key in ("n", "noise_std", "seed", "sampling_method")
        },
    }
    try:
        DATA_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
        return True
    except OSError:
        return False


def _serialize_model_state(model):
    state_dict = model.state_dict()
    serialized = {}
    for key, value in state_dict.items():
        if isinstance(value, torch.Tensor):
            serialized[key] = value.detach().cpu().numpy().tolist()
        else:
            serialized[key] = np.asarray(value).tolist()
    return serialized


def _detect_mlp_activation(model):
    network = getattr(model, "network", None)
    if network is None:
        return "leaky_relu"
    for layer in network:
        if isinstance(layer, nn.LeakyReLU):
            return "leaky_relu"
        if isinstance(layer, nn.ReLU):
            return "relu"
        if isinstance(layer, nn.Tanh):
            return "tanh"
    return "leaky_relu"


def _deserialize_model_state(state_dict_payload):
    deserialized = {}
    for key, value in state_dict_payload.items():
        deserialized[key] = torch.tensor(value, dtype=torch.float32)
    return deserialized


def _save_training_cache(trained_models, train_histories):
    payload = {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trained_models": {},
    }

    for ds_name, models in trained_models.items():
        if not models:
            continue
        payload["trained_models"][ds_name] = {}

        for model_name, model in models.items():
            history = train_histories.get(ds_name, {}).get(model_name, {})
            activation = None
            if not _is_cpn_architecture(model_name):
                activation = _detect_mlp_activation(model)
            payload["trained_models"][ds_name][model_name] = {
                "model_type": "CPN" if _is_cpn_architecture(model_name) else "MLP",
                "architecture": _format_architecture_with_mode(
                    model_name,
                    getattr(model, "input_mode", None) if _is_cpn_architecture(model_name) else None,
                ),
                "activation": activation,
                "cpn_input_mode": getattr(model, "input_mode", None) if _is_cpn_architecture(model_name) else None,
                "state_dict": _serialize_model_state(model),
                "metrics": {
                    "accuracy": float(history["accuracy"]) if history.get("accuracy") is not None else None,
                    "train_time_s": float(history["train_time_s"]) if history.get("train_time_s") is not None else None,
                },
            }

    try:
        TRAINING_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
        return True
    except OSError:
        return False


def _load_dataset_cache():
    if not DATA_CACHE_PATH.exists():
        return None
    try:
        payload = json.loads(DATA_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    raw_storage = payload.get("dataset_storage", {})
    dataset_storage = {}
    for ds_name, ds_data in raw_storage.items():
        dataset_storage[ds_name] = [
            (float(point[0]), float(point[1]), int(point[2]))
            for point in ds_data
            if isinstance(point, (list, tuple)) and len(point) == 3
        ]

    if not dataset_storage:
        return None

    active_dataset = payload.get("active_dataset", "RND")
    if active_dataset not in dataset_storage:
        active_dataset = next(iter(dataset_storage.keys()))

    sampling_method = payload.get("sampling_method", "ALL")

    data_params = payload.get("data_params", {}) if isinstance(payload.get("data_params", {}), dict) else {}
    saved_at = payload.get("saved_at")

    return {
        "dataset_storage": dataset_storage,
        "active_dataset": active_dataset,
        "sampling_method": sampling_method,
        "data_params": data_params,
        "saved_at": saved_at,
    }


def _load_training_cache(dataset_storage):
    if not TRAINING_CACHE_PATH.exists():
        return None
    try:
        payload = json.loads(TRAINING_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    raw_trained_models = payload.get("trained_models", {})
    if not isinstance(raw_trained_models, dict):
        return None

    loaded_models = {ds_name: {} for ds_name in dataset_storage.keys()}
    loaded_histories = {ds_name: {} for ds_name in dataset_storage.keys()}
    loaded_count = 0
    skipped_count = 0

    for ds_name, models_payload in raw_trained_models.items():
        if ds_name not in dataset_storage:
            skipped_count += 1
            continue
        if not isinstance(models_payload, dict):
            skipped_count += 1
            continue

        for model_name, model_payload in models_payload.items():
            if model_name not in ALL_ARCHITECTURES:
                skipped_count += 1
                continue
            if not isinstance(model_payload, dict):
                skipped_count += 1
                continue

            state_dict_payload = model_payload.get("state_dict", {})
            if not isinstance(state_dict_payload, dict):
                skipped_count += 1
                continue

            activation = "leaky_relu"
            if not _is_cpn_architecture(model_name):
                saved_activation = model_payload.get("activation")
                if isinstance(saved_activation, str) and saved_activation.strip():
                    activation = saved_activation.strip().lower()

            try:
                arch_config = ALL_ARCHITECTURES[model_name]
                if _is_cpn_architecture(model_name):
                    saved_cpn_input_mode = model_payload.get("cpn_input_mode")
                    if isinstance(saved_cpn_input_mode, str) and saved_cpn_input_mode.strip():
                        arch_config = dict(arch_config)
                        arch_config["input_mode"] = saved_cpn_input_mode.strip()

                model = _build_model(model_name, arch_config, activation)
                model.load_state_dict(_deserialize_model_state(state_dict_payload))
                model.eval()
            except (RuntimeError, ValueError, TypeError):
                skipped_count += 1
                continue

            metrics = model_payload.get("metrics", {})
            if not isinstance(metrics, dict):
                metrics = {}

            loaded_models[ds_name][model_name] = model
            loaded_histories[ds_name][model_name] = {
                "accuracy": metrics.get("accuracy"),
                "train_time_s": metrics.get("train_time_s"),
            }
            loaded_count += 1

    return {
        "saved_at": payload.get("saved_at"),
        "trained_models": loaded_models,
        "train_histories": loaded_histories,
        "loaded_count": loaded_count,
        "skipped_count": skipped_count,
    }


def _delete_dataset_cache():
    if not DATA_CACHE_PATH.exists():
        return False
    try:
        DATA_CACHE_PATH.unlink()
        return True
    except OSError:
        return False


def _delete_training_cache():
    if not TRAINING_CACHE_PATH.exists():
        return False
    try:
        TRAINING_CACHE_PATH.unlink()
        return True
    except OSError:
        return False


def main():
    log_path = install_terminal_output_logger()

    print("="*60)
    print("INTERLOCKED REGION CLASSIFICATION WITH MLPs + CPNs")
    print("="*60)
    print(f"Terminal output logging to: {log_path}")

    # Start with empty datasets; user generates via option 1.
    active_dataset = "RND"
    dataset_storage = {}
    data_points = []
    sampling_method = DATA_PARAMS.get("sampling_method", "ALL")
    dataset_plot_fig = None
    training_plot_fig = None
    training_f1_plot_fig = None
    fp_fn_plot_fig = None
    last_train_config = None
    last_mc_summary_rows = None
    last_mc_meta = None

    # Data split parameters - defaults: 64% train / 16% val / 20% test
    split_params = {
        "test_split": 0.2,  # 20%
        "val_split": 0.2    # 20% of remaining (16% overall)
    }

    loaded_cache = _load_dataset_cache()
    if loaded_cache is not None:
        dataset_storage = loaded_cache["dataset_storage"]
        active_dataset = loaded_cache["active_dataset"]
        sampling_method = loaded_cache["sampling_method"]
        for key in ("n", "noise_std", "seed", "sampling_method"):
            if key in loaded_cache["data_params"]:
                DATA_PARAMS[key] = loaded_cache["data_params"][key]
        data_points = dataset_storage.get(active_dataset, [])
        saved_at = loaded_cache.get("saved_at")
        if saved_at:
            print(f"\nLoaded persisted datasets from saved_datasets.json (saved at {saved_at}).")
        else:
            print("\nLoaded persisted datasets from saved_datasets.json.")
    else:
        print("\nNo datasets loaded. Use option 1 to generate datasets.")

    active_params = {k: DATA_PARAMS[k] for k in ("n", "noise_std", "seed")}
    print(f"Data parameters (active): {active_params}")
    print(f"Sampling method: {sampling_method}")
    
    # Calculate and display split percentages
    test_pct = split_params["test_split"] * 100
    val_pct = split_params["val_split"] * (1 - split_params["test_split"]) * 100
    train_pct = 100 - test_pct - val_pct
    print(f"Data split: {train_pct:.0f}% train / {val_pct:.0f}% validation / {test_pct:.0f}% test")

    # Create models dictionary - organized by dataset
    train_loaders, val_loaders, test_loaders, trained_models, train_histories = _init_dataloaders(
        dataset_storage, batch_size=32, test_split=split_params["test_split"], val_split=split_params["val_split"]
    )

    loaded_training_cache = _load_training_cache(dataset_storage)
    if loaded_training_cache is not None and loaded_training_cache["loaded_count"] > 0:
        for ds_name, models in loaded_training_cache["trained_models"].items():
            trained_models[ds_name].update(models)
        for ds_name, histories in loaded_training_cache["train_histories"].items():
            train_histories[ds_name].update(histories)

        training_saved_at = loaded_training_cache.get("saved_at")
        if training_saved_at:
            print(
                f"Loaded persisted training weights from saved_trainingsets.json "
                f"(saved at {training_saved_at})."
            )
        else:
            print("Loaded persisted training weights from saved_trainingsets.json.")

        skipped_count = loaded_training_cache.get("skipped_count", 0)
        if skipped_count:
            print(
                f"Loaded {loaded_training_cache['loaded_count']} model(s); "
                f"skipped {skipped_count} incompatible/missing entries."
            )
        else:
            print(f"Loaded {loaded_training_cache['loaded_count']} model(s).")

    plt.ion()

    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("1. Create and SaveDatasets")
        print("2. Display Current Dataset")
        print("3. Train and Save Datasets")
        print("4. Single Point Test (enter x, y)")
        print("5. Monte Carlo Training ( 20x opt3-not saved)")
        print("6. Cross-Dataset Comparison")
        print("7. List/Display FP/FN Points (one model)")
        print("8. Training Summary")        
        print("9. Cleanup Saved Datasets/Models/terminal_out")
        print("0. Exit")
        print("="*60)

        max_option = "9"
        choice = input(f"Select option (1-{max_option}, 0 to exit): ").strip()

        if choice == "1":
            print("\n" + "="*60)
            print("CREATE DATA SETS")
            print("="*60)
            
            # Configure data split percentages
            train_pct, val_pct, test_pct = _split_percentages(split_params)
            print(f"\nCurrent split: {train_pct:.0f}% train / {val_pct:.0f}% validation / {test_pct:.0f}% test")
            
            configure_split = input("Configure data split? (y/n, default n): ").strip().lower()
            if configure_split == 'y':
                test_input = input(f"Test percentage (default {test_pct:.0f}): ").strip()
                if test_input:
                    try:
                        test_value = float(test_input)
                        if 0 < test_value < 100:
                            split_params["test_split"] = test_value / 100
                        else:
                            print("Invalid value. Must be between 0 and 100. Keeping existing value.")
                    except ValueError:
                        print("Invalid value. Keeping existing test percentage.")
                
                # Recalculate for validation input
                remaining = 100 - (split_params["test_split"] * 100)
                current_val_pct = split_params["val_split"] * (1 - split_params["test_split"]) * 100
                
                val_input = input(f"Validation percentage (default {current_val_pct:.0f}, max {remaining:.0f}): ").strip()
                if val_input:
                    try:
                        val_value = float(val_input)
                        if 0 < val_value < remaining:
                            # val_split is fraction of remaining data after test split
                            split_params["val_split"] = val_value / (100 * (1 - split_params["test_split"]))
                        else:
                            print(f"Invalid value. Must be between 0 and {remaining:.0f}. Keeping existing value.")
                    except ValueError:
                        print("Invalid value. Keeping existing validation percentage.")
                
                # Display final split
                train_pct, val_pct, test_pct = _split_percentages(split_params)
                print(f"Final split: {train_pct:.0f}% train / {val_pct:.0f}% validation / {test_pct:.0f}% test")
            
            DATA_PARAMS["n"] = _read_int(
                f"\nNumber of points per region (default {DATA_PARAMS['n']}): ",
                default=DATA_PARAMS["n"],
                min_value=0,
            )

            dataset_storage, active_dataset, data_points, sampling_method = _generate_datasets(
                DATA_PARAMS, active_dataset
            )
            if _save_dataset_cache(dataset_storage, active_dataset, sampling_method, DATA_PARAMS):
                print(
                    "Datasets saved to saved_datasets.json "
                    f"at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                    "(overwrites previous saved datasets)."
                )
            else:
                print("Warning: could not save datasets to disk.")
            last_mc_summary_rows = None
            last_mc_meta = None
            if sampling_method == "ALL":
                # Confirmation of user input choices
                print("\n--- DATASET GENERATION CONFIRMATION ---")
                train_pct, val_pct, test_pct = _split_percentages(split_params)
                print(f"Split: {train_pct:.0f}% train / {val_pct:.0f}% validation / {test_pct:.0f}% test")
                print(f"Points per region: {DATA_PARAMS['n']}")
                print("Generated RND, CTR, and EDGE datasets")

            total_points = len(data_points)
            points_per_region = DATA_PARAMS["n"]
            print(f"Total points: {total_points} ({points_per_region} per region)")

            train_loaders, val_loaders, test_loaders, trained_models, train_histories = _init_dataloaders(
                dataset_storage, batch_size=32, test_split=split_params["test_split"], val_split=split_params["val_split"]
            )

        elif choice == "2":
            print("\n" + "="*60)
            print("DISPLAY CURRENT DATA SETS")
            print("="*60)
            if not dataset_storage:
                print("No datasets; recreate datasets first (option 1).")
                continue
            
            # Display dataset parameters
            print("\nDataset Parameters:")
            print(f"  Points per region: {DATA_PARAMS['n']}")
            print(f"  Noise std: {DATA_PARAMS['noise_std']}")
            print(f"  Seed: {DATA_PARAMS['seed']}")
            print(f"  Sampling method: {DATA_PARAMS.get('sampling_method', 'ALL')}")
            
            # Display split information
            train_pct, val_pct, test_pct = _split_percentages(split_params)
            print(f"  Data split: {train_pct:.0f}% train / {val_pct:.0f}% validation / {test_pct:.0f}% test")
            
            # Display dataset sizes
            print("\nDataset Sizes:")
            for ds_name in dataset_storage.keys():
                total = len(dataset_storage[ds_name])
                n_test = int(total * split_params["test_split"])
                n_trainval = total - n_test
                n_val = int(n_trainval * split_params["val_split"])
                n_train = n_trainval - n_val
                print(f"  {ds_name}: {total} total ({n_train} train, {n_val} val, {n_test} test)")
            
            dataset_plot_fig = plot_three_datasets(
                dataset_storage,
                DATA_PARAMS,
                plot_fig=dataset_plot_fig,
                block=False,
            )
            if dataset_plot_fig is None:
                print("Missing datasets; recreate datasets first (option 1).")
        elif choice == "3":
            if len(dataset_storage) <= 1:
                print("\nCreate datasets first (option 1) before training all datasets.")
                continue
            print("\n" + "="*60)
            print("TRAIN ON DATASETS")
            print("="*60)
            print(f"Python: {sys.executable}")
            print(f"Torch: {torch.__version__}")
            print(f"Device: {get_best_device()}")
            selected_datasets = _select_datasets(dataset_storage)
            if not selected_datasets:
                print("No datasets available to train on.")
                continue
            architectures_to_train = _select_architectures()

            epochs = _read_int("Number of epochs (default 100): ", default=100, min_value=1)
            optimizer_type = str(MLP_PARAMS.get("optimizer", "adam")).lower()
            lr = float(MLP_PARAMS.get("lr", 0.001))
            activation = str(MLP_PARAMS.get("activation", "leaky_relu")).lower()
            patience = _read_int("Early stopping patience (default 5): ", default=5, min_value=1)

            cpn_K_epoch_ratio = float(CPN_PARAMS.get("K_epoch_ratio", 0.6))
            cpn_auto_threshold = (str(CPN_PARAMS.get("threshold_mode", "auto")).lower() == "auto")
            cpn_fixed_threshold = None if cpn_auto_threshold else 0.5

            last_train_config = {
                "architectures_to_train": architectures_to_train,
                "epochs": epochs,
                "optimizer_type": optimizer_type,
                "lr": lr,
                "activation": activation,
                "patience": patience,
                "cpn_K_epoch_ratio": cpn_K_epoch_ratio,
                "cpn_auto_threshold": cpn_auto_threshold,
                "cpn_fixed_threshold": cpn_fixed_threshold,
            }

            # Train on selected datasets
            all_results = {}  # {dataset: {model_name: accuracy}}
            trainable_datasets = []
            for ds_name in selected_datasets:
                if not train_loaders.get(ds_name):
                    print(f"\n{'='*60}")
                    print(f"Skipping {ds_name} dataset (0 samples)")
                    print(f"{'='*60}")
                    continue
                trainable_datasets.append(ds_name)
                print(f"\n{'='*60}")
                print(f"Training on {ds_name} dataset")
                print(f"{'='*60}")
                all_results[ds_name] = {}

                for arch_name, arch_config in architectures_to_train:
                    display_mode = arch_config.get("input_mode") if _is_cpn_architecture(arch_name) else None
                    print(f"\n  Training {arch_name}: {_format_architecture_with_mode(arch_name, display_mode)}...")
                    model = _build_model(arch_name, arch_config, activation)
                    trained_model, train_losses, val_losses, test_losses, train_time_ms = _train_any_model(
                        arch_name,
                        model,
                        train_loaders[ds_name],
                        val_loaders[ds_name],
                        test_loaders[ds_name],
                        epochs=epochs,
                        lr=lr,
                        patience=patience,
                        verbose=True,
                        optimizer_type=optimizer_type,
                        cpn_K_epoch_ratio=cpn_K_epoch_ratio,
                        cpn_auto_threshold=cpn_auto_threshold,
                        cpn_fixed_threshold=cpn_fixed_threshold,
                    )
                    train_time_s = train_time_ms / 1000.0

                    trained_models[ds_name][arch_name] = trained_model
                    train_histories[ds_name][arch_name] = {
                        "train_losses": train_losses,
                        "val_losses": val_losses,
                        "test_losses": test_losses,
                        "val_f1s": list(getattr(trained_model, "val_f1s", [])),
                        "test_f1s": list(getattr(trained_model, "test_f1s", [])),
                        "train_time_s": train_time_s,
                        "accuracy": None,  # will be set below
                        "cpn_input_mode": getattr(trained_model, "input_mode", None) if _is_cpn_architecture(arch_name) else None,
                    }

                    if _is_cpn_architecture(arch_name):
                        total_params = int(trained_model.kohonen_weights.numel() + trained_model.grossberg_weights.numel())
                        print(f"    Total parameters saved: {total_params}")
                    else:
                        total_params = sum(param.numel() for param in trained_model.parameters())
                        print(f"    Total parameters saved: {total_params}")
                    tn, fp, fn, tp = _confusion_any_model(arch_name, trained_model, test_loaders[ds_name])
                    print("    Confusion (test set):")
                    print(f"      TN: {tn:5d}  FP: {fp:5d}")
                    print(f"      FN: {fn:5d}  TP: {tp:5d}")
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                    print(
                        f"      Precision: {precision:.3f}  Recall: {recall:.3f}  "
                        f"Specificity: {specificity:.3f}  F1: {f1:.3f}"
                    )
                    final_acc = _evaluate_any_model(arch_name, trained_model, test_loaders[ds_name])
                    all_results[ds_name][arch_name] = final_acc
                    train_histories[ds_name][arch_name]["accuracy"] = final_acc
                    print(f"    Test Accuracy: {final_acc*100:.2f}%")
                    print(f"    Training time: {train_time_s:.2f} s")

            # Display summary comparison
            points_per_cat = DATA_PARAMS.get("n", "?")
            total_points = 2 * points_per_cat if isinstance(points_per_cat, int) else "?"
            if trainable_datasets:
                print("\n" + "="*60)
                print(f"TRAINING SUMMARY - TOTAL POINTS: {total_points}, {activation.upper()} ACTIVATION")
                print("="*60)

                arch_col_width = 24
                acc_col_width = 10

                header_parts = [f"{'Architecture':{arch_col_width}s}"]
                for ds_name in trainable_datasets:
                    header_parts.append(f"{ds_name} %".center(acc_col_width))
                header_line = " | ".join(header_parts)
                print(header_line)
                print("-" * len(header_line))

                for arch_name, arch_config in architectures_to_train:
                    display_mode = arch_config.get("input_mode") if _is_cpn_architecture(arch_name) else None
                    arch_label = _format_architecture_with_mode(arch_name, display_mode)
                    row_parts = [f"{arch_label:{arch_col_width}s}"]
                    for ds_name in trainable_datasets:
                        acc = all_results[ds_name][arch_name]
                        row_parts.append(f"{acc * 100:9.2f}%")
                    print(" | ".join(row_parts))
            else:
                print("\nNo datasets have samples. Training skipped.")

            ordered_datasets = [name for name in ("RND", "CTR", "EDGE") if name in train_histories]
            if ordered_datasets:
                created_loss_fig = False
                if training_plot_fig is None or not plt.fignum_exists(training_plot_fig.number):
                    training_plot_fig = plt.figure(figsize=APP_FIG_SIZE)
                    created_loss_fig = True
                else:
                    training_plot_fig.clf()

                axes = training_plot_fig.subplots(1, len(ordered_datasets))
                if len(ordered_datasets) == 1:
                    axes = [axes]

                all_val_losses = []
                for ds_name in ordered_datasets:
                    histories = train_histories.get(ds_name, {})
                    for model_name in ALL_ARCHITECTURES:
                        if model_name not in histories:
                            continue
                        val_losses = histories[model_name].get("val_losses", [])
                        if val_losses:
                            all_val_losses.extend(val_losses)

                y_min = min(all_val_losses) if all_val_losses else None
                y_max = max(all_val_losses) if all_val_losses else None
                if y_min is not None and y_max is not None:
                    if y_min == y_max:
                        y_min -= 0.01
                        y_max += 0.01
                    padding = 0.05 * (y_max - y_min)
                    y_min -= padding
                    y_max += padding

                for ax, ds_name in zip(axes, ordered_datasets):
                    histories = train_histories.get(ds_name, {})
                    if not histories:
                        continue
                    for model_name in ALL_ARCHITECTURES:
                        if model_name not in histories:
                            continue
                        history = histories[model_name]
                        val_losses = history.get("val_losses", [])
                        if not val_losses:
                            continue
                        epochs_range = range(1, len(val_losses) + 1)
                        cpn_mode = history.get("cpn_input_mode") if _is_cpn_architecture(model_name) else None
                        arch = _format_architecture_with_mode(model_name, cpn_mode)
                        if len(val_losses) == 1:
                            # If training stops after epoch 1, draw a marker so the model
                            # is still visible on the loss axis and in the legend.
                            ax.plot(
                                [1],
                                [val_losses[0]],
                                marker="o",
                                linestyle="None",
                                label=f"{arch}",
                            )
                        else:
                            ax.plot(epochs_range, val_losses, label=f"{arch}")
                    ax.set_title(f"Validation Loss - {ds_name}")
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("Loss")
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax.grid(True, alpha=0.3)
                    handles, labels = ax.get_legend_handles_labels()
                    if handles:
                        ax.legend(fontsize=8)
                    if y_min is not None and y_max is not None:
                        ax.set_ylim(y_min, y_max)
                training_plot_fig.tight_layout()
                if created_loss_fig:
                    plt.figure(training_plot_fig.number)
                    plt.show(block=False)
                    plt.pause(0.001)
                else:
                    training_plot_fig.canvas.draw_idle()
                    training_plot_fig.canvas.flush_events()

                created_f1_fig = False
                if training_f1_plot_fig is None or not plt.fignum_exists(training_f1_plot_fig.number):
                    training_f1_plot_fig = plt.figure(figsize=APP_FIG_SIZE)
                    created_f1_fig = True
                else:
                    training_f1_plot_fig.clf()

                f1_axes = training_f1_plot_fig.subplots(1, len(ordered_datasets))
                if len(ordered_datasets) == 1:
                    f1_axes = [f1_axes]

                for ax, ds_name in zip(f1_axes, ordered_datasets):
                    histories = train_histories.get(ds_name, {})
                    if not histories:
                        continue
                    for model_name in ALL_ARCHITECTURES:
                        if model_name not in histories:
                            continue
                        history = histories[model_name]
                        val_f1s = history.get("val_f1s", [])
                        if not val_f1s:
                            continue
                        epochs_range = range(1, len(val_f1s) + 1)
                        cpn_mode = history.get("cpn_input_mode") if _is_cpn_architecture(model_name) else None
                        arch = _format_architecture_with_mode(model_name, cpn_mode)
                        if len(val_f1s) == 1:
                            ax.plot(
                                [1],
                                [val_f1s[0]],
                                marker="o",
                                linestyle="None",
                                label=f"{arch}",
                            )
                        else:
                            ax.plot(epochs_range, val_f1s, label=f"{arch}")
                    ax.set_title(f"Validation F1 - {ds_name}")
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("F1")
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax.set_ylim(0.0, 1.2)
                    ax.grid(True, alpha=0.3)
                    f1_handles, _ = ax.get_legend_handles_labels()
                    if f1_handles:
                        ax.legend(fontsize=8)

                training_f1_plot_fig.tight_layout()
                if created_f1_fig:
                    plt.figure(training_f1_plot_fig.number)
                    plt.show(block=False)
                    plt.pause(0.001)
                else:
                    training_f1_plot_fig.canvas.draw_idle()
                    training_f1_plot_fig.canvas.flush_events()

            print("\nResults are included in terminal_out.txt")

            if _save_training_cache(trained_models, train_histories):
                print(
                    "Training weights saved to saved_trainingsets.json "
                    f"at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                )
            else:
                print("Warning: could not save training weights to saved_trainingsets.json.")

        elif choice == "5":
            if len(dataset_storage) <= 1:
                print("\nCreate datasets first (option 1) before running Monte Carlo training.")
                continue
            if not dataset_storage:
                print("\nNo datasets; recreate datasets first (option 1).")
                continue
            if last_train_config is None:
                print("\nRun option 3 first to set the training configuration.")
                continue

            print("\n" + "="*60)
            print("MONTE CARLO TRAINING (REPEATED RUNS)")
            print("="*60)
            print(f"Python: {sys.executable}")
            print(f"Torch: {torch.__version__}")
            print(f"Device: {get_best_device()}")
            n_runs = _read_int("Number of Monte Carlo runs (default 20): ", default=20, min_value=2)
            base_seed = MC_BASE_SEED

            print("\nSelect architectures for Monte Carlo runs:")
            architectures_to_train = _select_architectures()
            if not architectures_to_train:
                print("No architectures selected. Using option-3 architecture selection.")
                architectures_to_train = last_train_config["architectures_to_train"]
            epochs = last_train_config["epochs"]
            optimizer_type = last_train_config["optimizer_type"]
            lr = last_train_config["lr"]
            activation = last_train_config["activation"]
            patience = last_train_config["patience"]
            cpn_K_epoch_ratio = last_train_config.get("cpn_K_epoch_ratio")
            cpn_auto_threshold = last_train_config.get("cpn_auto_threshold", False)
            cpn_fixed_threshold = last_train_config.get("cpn_fixed_threshold")

            ordered_datasets = _select_datasets(
                dataset_storage,
                prompt_text="Dataset(s) for Monte Carlo [RND, CTR, EDGE] (default ALL): ",
            )
            ordered_datasets = [name for name in ordered_datasets if dataset_storage.get(name)]
            if not ordered_datasets:
                print("No non-empty datasets found. Generate datasets first (option 1).")
                continue

            print(f"Using option-3 config -> activation: {activation}, optimizer: {optimizer_type}, lr: {lr}, epochs: {epochs}, patience: {patience}")
            if any(_is_cpn_architecture(name) for name, _ in architectures_to_train):
                print(
                    "CPN config -> "
                    f"K_epoch_ratio: {cpn_K_epoch_ratio}, "
                    f"auto_threshold: {cpn_auto_threshold}, "
                    f"fixed_threshold: {cpn_fixed_threshold}"
                )
            print(f"Datasets: {', '.join(ordered_datasets)}")
            print(f"Running {n_runs} Monte Carlo runs starting at seed {base_seed}...")

            mc_results = {
                ds_name: {
                    arch_name: {
                        "accuracy": [],
                        "precision": [],
                        "recall": [],
                        "specificity": [],
                        "f1": [],
                        "train_time_s": [],
                    }
                    for arch_name, _ in architectures_to_train
                }
                for ds_name in ordered_datasets
            }

            for run_idx in range(n_runs):
                run_seed = base_seed + run_idx
                print(f"\nRun {run_idx + 1}/{n_runs} (seed={run_seed})")

                np.random.seed(run_seed)
                torch.manual_seed(run_seed)

                for ds_name in ordered_datasets:
                    run_train_loader, run_val_loader, run_test_loader = prepare_data(
                        dataset_storage[ds_name],
                        test_split=split_params["test_split"],
                        val_split=split_params["val_split"],
                        batch_size=32,
                    )

                    for arch_name, arch_config in architectures_to_train:
                        model = _build_model(arch_name, arch_config, activation)
                        trained_model, _, _, _, train_time_ms = _train_any_model(
                            arch_name,
                            model,
                            run_train_loader,
                            run_val_loader,
                            run_test_loader,
                            epochs=epochs,
                            lr=lr,
                            patience=patience,
                            verbose=False,
                            optimizer_type=optimizer_type,
                            cpn_K_epoch_ratio=cpn_K_epoch_ratio,
                            cpn_auto_threshold=cpn_auto_threshold,
                            cpn_fixed_threshold=cpn_fixed_threshold,
                        )

                        tn, fp, fn, tp = _confusion_any_model(arch_name, trained_model, run_test_loader)
                        precision, recall, specificity, f1 = _compute_prsf1(tn, fp, fn, tp)
                        acc = _evaluate_any_model(arch_name, trained_model, run_test_loader)

                        metrics = mc_results[ds_name][arch_name]
                        metrics["accuracy"].append(acc)
                        metrics["precision"].append(precision)
                        metrics["recall"].append(recall)
                        metrics["specificity"].append(specificity)
                        metrics["f1"].append(f1)
                        metrics["train_time_s"].append(train_time_ms / 1000.0)

            print("\n" + "="*154)
            print("MONTE CARLO SUMMARY (MEAN ± STD, 95% CI OF MEAN)")
            print("="*154)
            print(f"{'Dataset':7s} | {'Architecture':20s} | {'Acc%':>16s} | {'P':>16s} | {'R':>16s} | {'S':>16s} | {'F1':>16s} | {'Time(s)':>16s}")
            print("-" * 154)

            summary_rows = []
            for ds_name in ordered_datasets:
                for arch_name, _arch_config in architectures_to_train:
                    m = mc_results[ds_name][arch_name]
                    acc_mean, acc_std, acc_ci = _mean_std_ci(m["accuracy"])
                    p_mean, p_std, p_ci = _mean_std_ci(m["precision"])
                    r_mean, r_std, r_ci = _mean_std_ci(m["recall"])
                    s_mean, s_std, s_ci = _mean_std_ci(m["specificity"])
                    f1_mean, f1_std, f1_ci = _mean_std_ci(m["f1"])
                    t_mean, t_std, t_ci = _mean_std_ci(m["train_time_s"])

                    arch_label = _format_architecture(arch_name)
                    if len(arch_label) > 20:
                        arch_label = arch_label[:17] + "..."

                    print(
                        f"{ds_name:7s} | {arch_label:20s} | "
                        f"{acc_mean*100:6.2f}±{acc_std*100:5.2f} | "
                        f"{p_mean:6.3f}±{p_std:5.3f} | "
                        f"{r_mean:6.3f}±{r_std:5.3f} | "
                        f"{s_mean:6.3f}±{s_std:5.3f} | "
                        f"{f1_mean:6.3f}±{f1_std:5.3f} | "
                        f"{t_mean:6.2f}±{t_std:5.2f}"
                    )

                    summary_rows.append({
                        "dataset": ds_name,
                        "architecture": _format_architecture(arch_name),
                        "acc": (acc_mean, acc_std, acc_ci),
                        "p": (p_mean, p_std, p_ci),
                        "r": (r_mean, r_std, r_ci),
                        "s": (s_mean, s_std, s_ci),
                        "f1": (f1_mean, f1_std, f1_ci),
                        "time": (t_mean, t_std, t_ci),
                    })

            last_mc_summary_rows = summary_rows
            last_mc_meta = {
                "n_runs": n_runs,
                "base_seed": base_seed,
                "activation": activation,
                "optimizer_type": optimizer_type,
                "lr": lr,
                "epochs": epochs,
                "patience": patience,
            }

            print("\nMonte Carlo summary is included in terminal_out.txt")

        elif choice == "4":
            if not any(any(models.values()) for models in trained_models.values()):
                print("\nNo trained models yet. Please train models first (option 3).")
                continue

            print("\n" + "="*60)
            print("SINGLE POINT TEST MENU")
            print("All trained models across RND/CTR/EDGE datasets")
            print("="*60)

            try:
                x_str = input("Enter x coordinate: ").strip()
                y_str = input("Enter y coordinate: ").strip()
                x = float(x_str)
                y = float(y_str)

                print("\n" + "-"*60)
                print(f"Predictions for point ({x:.4f}, {y:.4f}):")
                print("-"*60)

                all_conf_values = []
                for ds_name in ["RND", "CTR", "EDGE"]:
                    if ds_name not in trained_models or not trained_models[ds_name]:
                        continue
                    print(f"\nDataset: {ds_name}")
                    for model_name, model in trained_models[ds_name].items():
                        pred, conf = _predict_any_model(model_name, model, x, y)
                        all_conf_values.append(conf)
                        class_name = "C1" if pred == 0 else "C2"
                        arch = _format_architecture(model_name)
                        label = f"{model_name} {arch}"
                        print(f"{label:30s} -> {class_name} (confidence: {conf:.4f})")
                if all_conf_values:
                    avg_conf = sum(all_conf_values) / len(all_conf_values)
                    sorted_conf = sorted(all_conf_values)
                    mid = len(sorted_conf) // 2
                    if len(sorted_conf) % 2 == 0:
                        median_conf = (sorted_conf[mid - 1] + sorted_conf[mid]) / 2
                    else:
                        median_conf = sorted_conf[mid]
                    print("\nSummary (all datasets)")
                    print(f"Average confidence: {avg_conf:.4f}")
                    print(f"Median confidence: {median_conf:.4f}")

            except ValueError:
                print("Invalid input. Please enter valid numbers.")

        elif choice == "0":
            plt.close("all")
            print("\nExiting. Goodbye!")
            break

        elif choice == "6":
            if len(dataset_storage) <= 1:
                print("\nCreate datasets first (option 1) before cross-dataset comparison.")
                continue
            if not any(any(models.values()) for models in trained_models.values()):
                print("\nNo trained models yet. Please train models first (option 3).")
                continue

            print("\n" + "="*60)
            print("CROSS-DATASET COMPARISON")
            print("="*60)
            print("This tests models trained on one dataset against all datasets")
            print()

            # Find which datasets have trained models
            available_sources = [ds for ds in dataset_storage.keys() if trained_models[ds]]
            if not available_sources:
                print("No trained models available.")
                continue

            print("Select source dataset (models trained on):")
            for i, ds_name in enumerate(available_sources, 1):
                num_models = len(trained_models[ds_name])
                print(f"  {i}. {ds_name} ({num_models} models)")

            source_choice = input(f"Choice (1-{len(available_sources)}): ").strip()
            if not source_choice.isdigit() or not (1 <= int(source_choice) <= len(available_sources)):
                print("Invalid choice.")
                continue

            source_ds = available_sources[int(source_choice) - 1]
            available_models = list(trained_models[source_ds].keys())

            if not available_models:
                print(f"No models trained on {source_ds} dataset.")
                continue

            print(f"\nTesting models trained on {source_ds} across all datasets...")
            print("\n" + "="*60)
            print(f"CROSS PERFORMANCE USING {source_ds} DATASET")
            print("="*60)
            print(f"{'Architecture':24s} | ", end="")
            for test_ds in dataset_storage.keys():
                print(f"{test_ds:^10s} | ", end="")
            print()
            print("-"*70)

            cross_results = {}  # {model_name: {test_dataset: accuracy}}
            for model_name in available_models:
                hidden_layers = _format_architecture(model_name)
                cross_results[model_name] = {}
                print(f"{str(hidden_layers):24s} | ", end="")
                model = trained_models[source_ds][model_name]

                for test_ds in dataset_storage.keys():
                    acc = _evaluate_any_model(model_name, model, test_loaders[test_ds])
                    cross_results[model_name][test_ds] = acc
                    print(f"{acc*100:9.2f}% | ", end="")
                print()

            print("\nResults are included in terminal_out.txt")

        elif choice == "7":
            if not any(any(models.values()) for models in trained_models.values()):
                print("\nNo trained models yet. Please train models first (option 3).")
                continue

            if not dataset_storage:
                print("\nNo datasets; recreate datasets first (option 1).")
                continue

            limit = _read_int("Max points to list per category (default 20): ", default=20, min_value=1)

            available_model_names = [
                name for name in ALL_ARCHITECTURES.keys()
                if any(name in trained_models.get(ds_name, {}) for ds_name in dataset_storage.keys())
            ]
            if not available_model_names:
                print("No trained architectures available.")
                continue

            print("\nAvailable architectures for FP/FN:")
            for i, model_name in enumerate(available_model_names, 1):
                print(f"  {i}. {model_name}: {_format_architecture(model_name)}")

            model_choice = input(
                "Select architecture index/name (default: best per dataset): "
            ).strip()

            selected_model_name = None
            if model_choice:
                if model_choice.isdigit():
                    model_index = int(model_choice) - 1
                    if 0 <= model_index < len(available_model_names):
                        selected_model_name = available_model_names[model_index]
                    else:
                        print("Invalid index. Falling back to best per dataset.")
                elif model_choice in available_model_names:
                    selected_model_name = model_choice
                else:
                    print("Unknown architecture. Falling back to best per dataset.")

            fp_fn_by_dataset = {}

            print("\n" + "="*60)
            if selected_model_name is None:
                print("FP/FN POINTS FOR BEST MODEL PER DATASET")
            else:
                print(f"FP/FN POINTS FOR {selected_model_name} PER DATASET")
            print("="*60)

            for ds_name in dataset_storage.keys():
                ds_models = trained_models.get(ds_name, {})
                if not ds_models:
                    continue

                if selected_model_name is None:
                    best_model_name = None
                    best_acc = -1.0
                    for model_name, model in ds_models.items():
                        acc = _evaluate_any_model(model_name, model, test_loaders[ds_name])
                        if acc > best_acc:
                            best_acc = acc
                            best_model_name = model_name

                    if best_model_name is None:
                        continue
                    model_name_for_ds = best_model_name
                    model = ds_models[model_name_for_ds]
                    model_acc = best_acc
                else:
                    if selected_model_name not in ds_models:
                        print(f"\nDataset: {ds_name}")
                        print(f"Model {selected_model_name} not trained on this dataset.")
                        continue
                    model_name_for_ds = selected_model_name
                    model = ds_models[model_name_for_ds]
                    model_acc = _evaluate_any_model(model_name_for_ds, model, test_loaders[ds_name])

                fp_points, fn_points = _collect_fp_fn_points(model_name_for_ds, model, test_loaders[ds_name])
                arch = _format_architecture(model_name_for_ds)
                fp_fn_by_dataset[ds_name] = {
                    "fp": fp_points,
                    "fn": fn_points,
                    "model_name": model_name_for_ds,
                    "acc": model_acc,
                }

                print(f"\nDataset: {ds_name}")
                if selected_model_name is None:
                    print(f"Best model: {model_name_for_ds} {arch} | acc: {model_acc*100:.2f}%")
                else:
                    print(f"Model: {model_name_for_ds} {arch} | acc: {model_acc*100:.2f}%")
                _print_point_list("FP (pred C2, true C1)", fp_points, limit)
                _print_point_list("FN (pred C1, true C2)", fn_points, limit)

            if fp_fn_by_dataset:
                fp_fn_plot_fig = plot_three_datasets_with_fp_fn(
                    dataset_storage,
                    fp_fn_by_dataset,
                    plot_fig=fp_fn_plot_fig,
                    block=False,
                )

        elif choice == "8":
            points_per_cat = DATA_PARAMS.get("n", "?")
            ordered_datasets = _select_datasets(
                dataset_storage,
                prompt_text="Dataset(s) for summary [RND, CTR, EDGE] (default ALL): ",
            )
            if not ordered_datasets:
                print("No datasets available. Create datasets first (option 1).")
                continue
            print("\nSelect architectures for summary:")
            selected_archs = _select_architectures()
            selected_arch_names = [name for name, _ in selected_archs]
            model_names = [
                name for name in selected_arch_names
                if any(name in train_histories.get(ds, {}) for ds in ordered_datasets)
            ]
            if not model_names:
                print("No recorded training times found.")
                continue

            # 1. Accuracy Table
            print("\n" + "="*60)
            print(f"TRAINING SUMMARY - ACCURACY (%), {points_per_cat} POINTS PER CAT")
            print("="*60)
            arch_col_width = 24
            acc_col_width = 10
            header_parts = [f"{'Architecture':{arch_col_width}s}"]
            for ds_name in ordered_datasets:
                header_parts.append(f"{ds_name} %".center(acc_col_width))
            header_line = " | ".join(header_parts)
            print(header_line)
            print("-" * len(header_line))
            accuracy_table_lines = [header_line, "-" * len(header_line)]
            for model_name in model_names:
                arch = _format_architecture(model_name)
                row_parts = [f"{str(arch):{arch_col_width}s}"]
                for ds_name in ordered_datasets:
                    acc = train_histories.get(ds_name, {}).get(model_name, {}).get("accuracy")
                    row_parts.append(f"{acc * 100:9.2f}%" if acc is not None else f"{'--':>9s}")
                line = " | ".join(row_parts)
                print(line)
                accuracy_table_lines.append(line)

            # 2. CPU Time Table
            print("\n" + "="*60)
            print(f"TRAINING TIME SUMMARY - {points_per_cat} POINTS PER CAT")
            print("="*60)
            model_col_width = 34
            time_col_width = 10
            header_parts = [f"{'Model (arch)':{model_col_width}s}"]
            for ds_name in ordered_datasets:
                header_parts.append(f"{ds_name} s".center(time_col_width))
            header_parts.append("avg s".center(time_col_width))
            header_line = " | ".join(header_parts)
            print(header_line)
            print("-" * len(header_line))
            cpu_time_table_lines = [header_line, "-" * len(header_line)]
            for model_name in model_names:
                arch = _format_architecture(model_name)
                label = f"{model_name} {arch}"
                if len(label) > model_col_width:
                    label = label[:model_col_width - 3] + "..."
                row_parts = [f"{label:{model_col_width}s}"]
                times = []
                for ds_name in ordered_datasets:
                    time_s = train_histories.get(ds_name, {}).get(model_name, {}).get("train_time_s")
                    if time_s is None:
                        row_parts.append(f"{'--':>9s}")
                    else:
                        row_parts.append(f"{time_s:9.2f}")
                        times.append(time_s)
                avg_time = sum(times) / len(times) if times else None
                row_parts.append(f"{avg_time:9.2f}" if avg_time is not None else f"{'--':>9s}")
                line = " | ".join(row_parts)
                print(line)
                cpu_time_table_lines.append(line)

            # 2b. Parameter Count Table
            print("\n" + "="*60)
            print("PARAMETER COUNT SUMMARY - CURRENT ARCHITECTURES")
            print("="*60)
            param_col_width = 24
            param_header = f"{'Architecture':{arch_col_width}s} | {'Params':>{param_col_width}s}"
            print(param_header)
            print("-" * len(param_header))
            param_table_lines = [param_header, "-" * len(param_header)]
            for model_name in model_names:
                arch = _format_architecture(model_name)
                model_for_params = None
                for ds_name in ordered_datasets:
                    candidate = trained_models.get(ds_name, {}).get(model_name)
                    if candidate is not None:
                        model_for_params = candidate
                        break
                if model_for_params is None:
                    param_text = "N/A"
                else:
                    if _is_cpn_architecture(model_name):
                        kohonen_weight_count = int(model_for_params.kohonen_weights.numel())
                        grossberg_weight_count = int(model_for_params.grossberg_weights.numel())
                        param_text = f"{(kohonen_weight_count + grossberg_weight_count):,}"
                    else:
                        param_text = f"{sum(param.numel() for param in model_for_params.parameters()):,}"
                line = f"{str(arch):{arch_col_width}s} | {param_text:>{param_col_width}s}"
                print(line)
                param_table_lines.append(line)

            # 3. P/R/S/F1 Table
            print("\n" + "="*60)
            print(f"PRECISION / RECALL / SPECIFICITY / F1 SUMMARY - {points_per_cat} POINTS PER CAT")
            print("="*60)
            header_parts = [f"{'Architecture':{arch_col_width}s}"]
            for ds_name in ordered_datasets:
                header_parts.append(f"{ds_name} P/R/S/F1".center(24))
            header_line = " | ".join(header_parts)
            print(header_line)
            print("-" * len(header_line))
            prsf1_table_lines = [header_line, "-" * len(header_line)]
            for model_name in model_names:
                arch = _format_architecture(model_name)
                row_parts = [f"{str(arch):{arch_col_width}s}"]
                for ds_name in ordered_datasets:
                    model = trained_models.get(ds_name, {}).get(model_name)
                    if model is None:
                        row_parts.append(f"{'--':>23s}")
                        continue
                    tn, fp, fn, tp = _confusion_any_model(model_name, model, test_loaders[ds_name])
                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                    row_parts.append(f"{precision:.3f}/{recall:.3f}/{specificity:.3f}/{f1:.3f}".center(24))
                line = " | ".join(row_parts)
                print(line)
                prsf1_table_lines.append(line)

            if last_mc_summary_rows and last_mc_meta:
                print("\n" + "="*60)
                print("MONTE CARLO SNAPSHOT (FROM OPTION 8)")
                print("="*60)
                print(
                    f"Runs: {last_mc_meta['n_runs']}, Base seed: {last_mc_meta['base_seed']}, "
                    f"Act: {last_mc_meta['activation']}, Opt: {last_mc_meta['optimizer_type']}, "
                    f"LR: {last_mc_meta['lr']}, Epochs: {last_mc_meta['epochs']}, Patience: {last_mc_meta['patience']}"
                )
                print(f"{'Dataset':7s} | {'Architecture':20s} | {'Acc%':>16s} | {'F1':>16s} | {'Time(s)':>16s}")
                print("-" * 92)
                for row in last_mc_summary_rows:
                    arch_label = row["architecture"]
                    if len(arch_label) > 20:
                        arch_label = arch_label[:17] + "..."
                    print(
                        f"{row['dataset']:7s} | {arch_label:20s} | "
                        f"{row['acc'][0]*100:6.2f}±{row['acc'][1]*100:5.2f} | "
                        f"{row['f1'][0]:6.3f}±{row['f1'][1]:5.3f} | "
                        f"{row['time'][0]:6.2f}±{row['time'][1]:5.2f}"
                    )

            print("\nSummary is included in terminal_out.txt")

        elif choice == "9":
            print("\n" + "="*60)
            print("CLEANUP")
            print("="*60)

            clear_test = input("Clear test data? (y/n): ").strip().lower() == "y"
            clear_train = input("Clear training data? (y/n): ").strip().lower() == "y"

            if clear_test:
                dataset_storage = {}
                active_dataset = "RND"
                data_points = []
                train_loaders = {}
                val_loaders = {}
                test_loaders = {}
                trained_models = {}
                train_histories = {}
                last_train_config = None
                last_mc_summary_rows = None
                last_mc_meta = None
                dataset_plot_fig = None
                training_plot_fig = None
                training_f1_plot_fig = None
                fp_fn_plot_fig = None
                plt.close("all")
                if _delete_dataset_cache():
                    print("Persisted datasets removed (saved_datasets.json).")
                if _delete_training_cache():
                    print("Persisted training weights removed (saved_trainingsets.json).")
                print("Datasets cleared.")
                print("Test data cleared.")
            if clear_train:
                trained_models = {ds: {} for ds in trained_models.keys()}
                train_histories = {ds: {} for ds in train_histories.keys()}
                last_train_config = None
                last_mc_summary_rows = None
                last_mc_meta = None
                training_plot_fig = None
                training_f1_plot_fig = None
                fp_fn_plot_fig = None
                if _delete_training_cache():
                    print("Persisted training weights removed (saved_trainingsets.json).")
                print("Training data cleared.")

            results_path = TERMINAL_LOG_PATH
            if results_path.exists():
                keep_str = input("Leave how many last lines? (default 100, range 1-100): ").strip()
                keep_lines = 100
                if keep_str:
                    try:
                        keep_lines = int(keep_str)
                    except ValueError:
                        keep_lines = 100
                keep_lines = max(1, min(100, keep_lines))

                try:
                    lines = results_path.read_text(encoding="utf-8").splitlines()
                except UnicodeDecodeError:
                    try:
                        lines = results_path.read_text(encoding="cp1252").splitlines()
                    except UnicodeDecodeError:
                        lines = results_path.read_text(encoding="utf-8", errors="replace").splitlines()
                remaining = lines[-keep_lines:] if lines else []
                results_path.write_text("\n".join(remaining) + ("\n" if remaining else ""), encoding="utf-8")
                print(f"terminal_out.txt trimmed to last {keep_lines} lines.")
            else:
                print("terminal_out.txt not found; nothing to trim.")

        else:
            print("Invalid option. Please select 0-9.")


if __name__ == "__main__":
    main()
