import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path

from regions import classify_points, get_region_paths, build_c1_boundary


_BOUNDARY_RADIUS = 1e-6
_APP_FIG_SIZE = (14, 5)


# ============================
# Region Definitions
# ============================

_REGION_PATHS = get_region_paths()
_C1_PATH = _REGION_PATHS["C1"]
_C2_PATH = _REGION_PATHS["C2"]


# ============================
# Data Generation Helpers
# ============================

def _plot_interlocked_region_boundaries(ax):
    c1_x, c1_y = build_c1_boundary()
    c2_x, c2_y = -c1_x, -c1_y - 1.0

    c2_points = np.column_stack([c2_x, c2_y])
    c2_keep = ~_C1_PATH.contains_points(c2_points, radius=_BOUNDARY_RADIUS)
    shared_arc = (np.abs(c2_x ** 2 + (c2_y + 1.0) ** 2 - 1.0) <= 1e-3) & (c2_x >= 0.0)
    c2_keep &= ~shared_arc

    ax.fill(c1_x, c1_y, color="#CCE5FF", alpha=0.7, zorder=0, edgecolor="none")
    ax.fill(c2_x, c2_y, color="#FFE5CC", alpha=0.7, zorder=0, edgecolor="none")
    c2_x = np.where(c2_keep, c2_x, np.nan)
    c2_y = np.where(c2_keep, c2_y, np.nan)
    ax.plot(c2_x, c2_y, color="tab:orange", lw=2.5, zorder=1)
    ax.plot(c1_x, c1_y, color="tab:blue", lw=2.5, zorder=2)

    seg_y = np.array([-3.0, -2.0])
    seg_x = np.zeros_like(seg_y)
    ax.plot(seg_x, seg_y, color="tab:orange", lw=2.5, zorder=1)


def _plot_three_sampling_methods(rnd_data, ctr_data, edge_data, plot_fig=None, block=False):
    """Plot side-by-side comparison of RND, CTR, and EDGE sampling methods."""
    created_new = False
    if plot_fig is None or not plt.fignum_exists(plot_fig.number):
        plot_fig = plt.figure(figsize=_APP_FIG_SIZE)
        created_new = True
    else:
        plot_fig.clf()

    ax1, ax2, ax3 = plot_fig.subplots(1, 3)

    rnd_count = len(rnd_data)
    ctr_count = len(ctr_data)
    edge_count = len(edge_data)

    # Extract data for RND
    x_c1_rnd = [p[0] for p in rnd_data if p[2] == 0]
    y_c1_rnd = [p[1] for p in rnd_data if p[2] == 0]
    x_c2_rnd = [p[0] for p in rnd_data if p[2] == 1]
    y_c2_rnd = [p[1] for p in rnd_data if p[2] == 1]

    # Extract data for CTR
    x_c1_ctr = [p[0] for p in ctr_data if p[2] == 0]
    y_c1_ctr = [p[1] for p in ctr_data if p[2] == 0]
    x_c2_ctr = [p[0] for p in ctr_data if p[2] == 1]
    y_c2_ctr = [p[1] for p in ctr_data if p[2] == 1]

    # Extract data for EDGE
    x_c1_edge = [p[0] for p in edge_data if p[2] == 0]
    y_c1_edge = [p[1] for p in edge_data if p[2] == 0]
    x_c2_edge = [p[0] for p in edge_data if p[2] == 1]
    y_c2_edge = [p[1] for p in edge_data if p[2] == 1]

    # Plot RND (left subplot)
    ax1.plot(x_c1_rnd, y_c1_rnd, '.', label='C1', alpha=0.6, markersize=3)
    ax1.plot(x_c2_rnd, y_c2_rnd, '.', label='C2', alpha=0.6, markersize=3)
    _plot_interlocked_region_boundaries(ax1)
    ax1.set_xlabel('$x_1$')
    ax1.set_ylabel('$x_2$')
    ax1.set_title(f'RND (Uniform Random Sampling) - {rnd_count} points')
    ax1.set_aspect('equal', 'box')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Plot CTR (middle subplot)
    ax2.plot(x_c1_ctr, y_c1_ctr, '.', label='C1', alpha=0.6, markersize=3)
    ax2.plot(x_c2_ctr, y_c2_ctr, '.', label='C2', alpha=0.6, markersize=3)
    _plot_interlocked_region_boundaries(ax2)
    ax2.set_xlabel('$x_1$')
    ax2.set_ylabel('$x_2$')
    ax2.set_title(f'CTR (Center-Weighted Sampling)) - {ctr_count} points')
    ax2.set_aspect('equal', 'box')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Plot EDGE (right subplot)
    ax3.plot(x_c1_edge, y_c1_edge, '.', label='C1', alpha=0.6, markersize=3)
    ax3.plot(x_c2_edge, y_c2_edge, '.', label='C2', alpha=0.6, markersize=3)
    _plot_interlocked_region_boundaries(ax3)
    ax3.set_xlabel('$x_1$')
    ax3.set_ylabel('$x_2$')
    ax3.set_title(f'EDGE (Boundary-Attracted Sampling) - {edge_count} points')
    ax3.set_aspect('equal', 'box')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    plot_fig.tight_layout()
    # Keep behavior consistent with the interactive CLI loop in dash.py and
    # keep a persistent figure handle alive across repeated option-2 calls.
    plt.figure(plot_fig.number)
    if block:
        plt.show(block=True)
    else:
        if created_new:
            plt.show(block=False)
            plt.pause(0.001)
        else:
            plot_fig.canvas.draw_idle()
            plot_fig.canvas.flush_events()
    return plot_fig


def plot_three_datasets_with_fp_fn(dataset_storage, fp_fn_by_dataset, plot_fig=None, block=False):
    """Plot datasets with FP/FN points overlaid in a persistent window."""
    created_new = False
    if plot_fig is None or not plt.fignum_exists(plot_fig.number):
        plot_fig = plt.figure(figsize=_APP_FIG_SIZE)
        created_new = True
    else:
        plot_fig.clf()

    ax1, ax2, ax3 = plot_fig.subplots(1, 3)

    panels = [
        ("RND", dataset_storage.get("RND"), ax1),
        ("CTR", dataset_storage.get("CTR"), ax2),
        ("EDGE", dataset_storage.get("EDGE"), ax3),
    ]

    for ds_name, data, ax in panels:
        if not data:
            ax.set_axis_off()
            continue

        x_c1 = [p[0] for p in data if p[2] == 0]
        y_c1 = [p[1] for p in data if p[2] == 0]
        x_c2 = [p[0] for p in data if p[2] == 1]
        y_c2 = [p[1] for p in data if p[2] == 1]

        ax.plot(x_c1, y_c1, '.', label='C1', alpha=0.6, markersize=3)
        ax.plot(x_c2, y_c2, '.', label='C2', alpha=0.6, markersize=3)
        _plot_interlocked_region_boundaries(ax)

        fp_fn = fp_fn_by_dataset.get(ds_name, {})
        fp_points = fp_fn.get("fp", [])
        fn_points = fp_fn.get("fn", [])
        if fp_points:
            fp_x, fp_y = zip(*fp_points)
            ax.scatter(fp_x, fp_y, s=30, marker='o', c='#2ECC71', label='FP')
        if fn_points:
            fn_x, fn_y = zip(*fn_points)
            ax.scatter(fn_x, fn_y, s=30, marker='o', c='#E74C3C', label='FN')

        model_name = fp_fn.get("model_name")
        acc = fp_fn.get("acc")
        suffix = ""
        if model_name is not None and acc is not None:
            suffix = f" | {model_name} ({acc * 100:.2f}%)"
        ax.set_title(f"{ds_name} with FP/FN{suffix}")
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_aspect('equal', 'box')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plot_fig.tight_layout()
    plt.figure(plot_fig.number)
    if block:
        plt.show(block=True)
    else:
        if created_new:
            plt.show(block=False)
            plt.pause(0.001)
        else:
            plot_fig.canvas.draw_idle()
            plot_fig.canvas.flush_events()
    return plot_fig


# ============================
# Data Generation Function
# ============================

def generate_interlocked_region_data(
    n=600,
    noise_std=0.0,
    seed=None,
    plot=False,
    sampling_method="RND"
):
    """
    Generate datasets for regions defined in regions.py.

    Parameters:
    -----------
    n : int
        Number of points per region (default 600)
    noise_std : float
        Standard deviation for Gaussian noise added to samples
    seed : int or None
        RNG seed for reproducible sampling
    plot : bool
        Whether to plot generated samples
    sampling_method : str
        "RND", "CTR", "EDGE", or "ALL"
    """
    rng = np.random.default_rng(seed)

    def _region_bounds(path: Path) -> tuple[float, float, float, float]:
        vertices = np.asarray(path.vertices)
        min_x, min_y = vertices.min(axis=0)
        max_x, max_y = vertices.max(axis=0)
        return min_x, max_x, min_y, max_y

    def _sample_region(region: str, sampler, n_samples: int, max_batches: int = 200) -> np.ndarray:
        if n_samples <= 0:
            return np.empty((0, 2))
        points: list[np.ndarray] = []
        for _ in range(max_batches):
            batch = max(256, n_samples)
            candidates = sampler(batch)
            mask = classify_points(candidates)[region]
            if np.any(mask):
                points.append(candidates[mask])
            if sum(len(p) for p in points) >= n_samples:
                break
        if not points or sum(len(p) for p in points) < n_samples:
            raise RuntimeError(f"Unable to sample {n_samples} points for {region}.")
        return np.vstack(points)[:n_samples]

    def _uniform_sampler(region: str):
        path = _REGION_PATHS[region]
        min_x, max_x, min_y, max_y = _region_bounds(path)

        def sampler(batch: int) -> np.ndarray:
            x = rng.uniform(min_x, max_x, batch)
            y = rng.uniform(min_y, max_y, batch)
            return np.column_stack([x, y])

        return sampler

    def _center_sampler(region: str, sigma: float):
        path = _REGION_PATHS[region]
        center = np.asarray(path.vertices).mean(axis=0)

        def sampler(batch: int) -> np.ndarray:
            x = rng.normal(center[0], sigma, batch)
            y = rng.normal(center[1], sigma, batch)
            return np.column_stack([x, y])

        return sampler

    def _edge_sampler(region: str, sigma: float):
        path = _REGION_PATHS[region]
        vertices = np.asarray(path.vertices)

        def sampler(batch: int) -> np.ndarray:
            boundary_batch = max(1, int(0.15 * batch))
            vertex_batch = batch - boundary_batch

            if vertex_batch > 0:
                idx = rng.integers(0, len(vertices), size=vertex_batch)
                base = vertices[idx]
                noise = rng.normal(scale=sigma, size=base.shape)
                vertex_points = base + noise
            else:
                vertex_points = np.empty((0, 2))

            shared_count = max(1, boundary_batch // 2)
            region_count = boundary_batch - shared_count

            y_shared = rng.uniform(-1.0, 0.0, shared_count)
            x_shared = rng.normal(0.0, sigma, shared_count)
            shared_points = np.column_stack([x_shared, y_shared])

            if region == "C1":
                y_region = rng.uniform(1.0, 2.0, region_count)
            elif region == "C2":
                y_region = rng.uniform(-3.0, -2.0, region_count)
            else:
                y_region = rng.uniform(-1.0, 0.0, region_count)
            x_region = rng.normal(0.0, sigma, region_count)
            region_points = np.column_stack([x_region, y_region])

            boundary_points = np.vstack([shared_points, region_points])

            return np.vstack([vertex_points, boundary_points])

        return sampler

    def _sample_pair(method: str) -> tuple[np.ndarray, np.ndarray]:
        if method == "CTR":
            c1 = _sample_region("C1", _center_sampler("C1", sigma=0.8), n)
            c2 = _sample_region("C2", _center_sampler("C2", sigma=0.8), n)
        elif method == "EDGE":
            c1 = _sample_region("C1", _edge_sampler("C1", sigma=0.08), n)
            c2 = _sample_region("C2", _edge_sampler("C2", sigma=0.08), n)
        else:  # "RND" or default
            c1 = _sample_region("C1", _uniform_sampler("C1"), n)
            c2 = _sample_region("C2", _uniform_sampler("C2"), n)
        return c1, c2

    # Choose sampling method
    if sampling_method == "ALL":
        # Generate all three datasets
        c1_rnd, c2_rnd = _sample_pair("RND")
        c1_ctr, c2_ctr = _sample_pair("CTR")
        c1_edge, c2_edge = _sample_pair("EDGE")

        if noise_std > 0:
            c1_rnd += noise_std * rng.standard_normal(c1_rnd.shape)
            c2_rnd += noise_std * rng.standard_normal(c2_rnd.shape)

            c1_ctr += noise_std * rng.standard_normal(c1_ctr.shape)
            c2_ctr += noise_std * rng.standard_normal(c2_ctr.shape)

            c1_edge += noise_std * rng.standard_normal(c1_edge.shape)
            c2_edge += noise_std * rng.standard_normal(c2_edge.shape)

        rnd_data = [(c1_rnd[i, 0], c1_rnd[i, 1], 0) for i in range(n)] + \
                   [(c2_rnd[i, 0], c2_rnd[i, 1], 1) for i in range(n)]
        ctr_data = [(c1_ctr[i, 0], c1_ctr[i, 1], 0) for i in range(n)] + \
                   [(c2_ctr[i, 0], c2_ctr[i, 1], 1) for i in range(n)]
        edge_data = [(c1_edge[i, 0], c1_edge[i, 1], 0) for i in range(n)] + \
                    [(c2_edge[i, 0], c2_edge[i, 1], 1) for i in range(n)]

        if plot:
            _plot_three_sampling_methods(rnd_data, ctr_data, edge_data)

        return rnd_data, ctr_data, edge_data

    c1, c2 = _sample_pair(sampling_method)

    if noise_std > 0:
        c1 += noise_std * rng.standard_normal(c1.shape)
        c2 += noise_std * rng.standard_normal(c2.shape)

    c1_tuples = [(c1[i, 0], c1[i, 1], 0) for i in range(n)]
    c2_tuples = [(c2[i, 0], c2[i, 1], 1) for i in range(n)]
    data = c1_tuples + c2_tuples

    if plot:
        _, ax = plt.subplots(figsize=(8, 8))
        ax.plot(c1[:, 0], c1[:, 1], '.', label='C1', alpha=0.6)
        ax.plot(c2[:, 0], c2[:, 1], '.', label='C2', alpha=0.6)
        _plot_interlocked_region_boundaries(ax)
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_title('Interlocked Annulus Regions')
        ax.set_aspect('equal', 'box')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.show()

    return data


# ============================
# Data Generation Configuration (easily modifiable)
# ============================

DATA_PARAMS = {
    "n": 1000,            # Number of points per region
    "noise_std": 0.0,      # Gaussian noise (0 for clean boundaries)
    "seed": 7,
    "sampling_method": "ALL",  # "RND" (uniform random), "CTR" (center-weighted), "EDGE" (boundary-attracted), or "ALL" (generate all three)
}


def plot_dataset(data_points, data_params, active_dataset, plot_fig=None, block=True):
    """Plot a single dataset with boundaries and return the figure handle."""
    created_new = False
    if plot_fig is None or not plt.fignum_exists(plot_fig.number):
        plot_fig = plt.figure(figsize=_APP_FIG_SIZE)
        created_new = True
    else:
        plot_fig.clf()
        plt.figure(plot_fig.number)

    x_data = np.array([[x, y] for x, y, _ in data_points])
    c1_mask = np.array([label == 0 for _, _, label in data_points])
    c2_mask = np.array([label == 1 for _, _, label in data_points])

    plt.plot(x_data[c1_mask, 0], x_data[c1_mask, 1], '.', label='C1', alpha=0.6)
    plt.plot(x_data[c2_mask, 0], x_data[c2_mask, 1], '.', label='C2', alpha=0.6)

    _plot_interlocked_region_boundaries(plt.gca())
    plt.xlabel('$x_1$')
    plt.ylabel('$x_2$')
    n_points = data_params.get("n", "?") if isinstance(data_params, dict) else "?"
    plt.title(f'Interlocked Annulus Regions Dataset ({active_dataset}, n={n_points})')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if block:
        plt.show(block=True)
    else:
        if created_new:
            plt.show(block=False)
            plt.pause(0.001)
        else:
            plot_fig.canvas.draw_idle()
            plot_fig.canvas.flush_events()
    return plot_fig


def generate_intertwined_spirals(*args, **kwargs):
    """Backward-compatible alias for generate_interlocked_region_data()."""
    return generate_interlocked_region_data(*args, **kwargs)


def plot_three_datasets(dataset_storage, data_params, plot_fig=None, block=False):
    """Plot RND, CTR, and EDGE datasets side-by-side in one persistent window."""
    rnd_data = dataset_storage.get("RND")
    ctr_data = dataset_storage.get("CTR")
    edge_data = dataset_storage.get("EDGE")
    if rnd_data is None or ctr_data is None or edge_data is None:
        return None
    rnd_data = rnd_data or []
    ctr_data = ctr_data or []
    edge_data = edge_data or []
    return _plot_three_sampling_methods(
        rnd_data,
        ctr_data,
        edge_data,
        plot_fig=plot_fig,
        block=block,
    )


__all__ = [
    "DATA_PARAMS",
    "generate_interlocked_region_data",
    "generate_intertwined_spirals",
    "plot_dataset",
    "plot_three_datasets",
    "plot_three_datasets_with_fp_fn",
]
