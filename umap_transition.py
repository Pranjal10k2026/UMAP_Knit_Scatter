from manim import *
import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os
import umap


def load_sklearn_dataset(name="digits", max_samples=800, seed=42):
    """Load a built-in sklearn dataset and return (X, y, class_names)."""
    loaders = {
        "digits": datasets.load_digits,                 # 1797 rows x 64 cols (10 classes)
        "wine": datasets.load_wine,                     # 178 rows x 13 cols (3 classes)
        "breast_cancer": datasets.load_breast_cancer,   # 569 rows x 30 cols (2 classes)
        "iris": datasets.load_iris,                     # 150 rows x 4 cols (3 classes)
        "olivetti": datasets.fetch_olivetti_faces,      # 400 rows x 4096 cols (40 classes - high-dim!)
    }
    if name not in loaders:
        raise ValueError(f"Choose from: {list(loaders.keys())}")

    data = loaders[name]()
    X, y = data.data, data.target
    target_names = getattr(data, "target_names", [f"Class {i}" for i in np.unique(y)])

    # For Olivetti (40 classes), keep the first 10 classes so colors remain distinct
    if name == "olivetti":
        mask = y < 10
        X, y = X[mask], y[mask]
        target_names = [f"Person {i}" for i in range(10)]

    # Subsample if dataset exceeds max_samples
    rng = np.random.default_rng(seed)
    if len(X) > max_samples:
        idx = rng.choice(len(X), size=max_samples, replace=False)
        X, y = X[idx], y[idx]

    X = StandardScaler().fit_transform(X)

    # Optional PCA pre-reduction if columns > 50 (ideal for 500-1000+ column datasets)
    if X.shape[1] > 50:
        X = PCA(n_components=min(50, X.shape[0] - 1), random_state=seed).fit_transform(X)

    return X, y, [str(label) for label in target_names]


def compute_aligned_umap(dataset_name="digits", max_samples=800, seed=42):
    X, y, class_names = load_sklearn_dataset(dataset_name, max_samples, seed)
    n_samples = len(X)

    # 2D UMAP
    emb_2d = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(X)
    emb_2d = (emb_2d - emb_2d.mean(axis=0)) / emb_2d.std(axis=0) * 1.4
    emb_2d = np.clip(emb_2d, -3.5, 3.5)

    # 3D UMAP initialized from 2D + small Z jitter for smooth alignment
    rng = np.random.default_rng(seed)
    init_3d = np.hstack([emb_2d, rng.normal(0, 0.05, size=(n_samples, 1))])
    emb_3d = umap.UMAP(
        n_components=3, n_neighbors=15, min_dist=0.1, init=init_3d, random_state=seed
    ).fit_transform(X)
    emb_3d = (emb_3d - emb_3d.mean(axis=0)) / emb_3d.std(axis=0) * 1.4
    emb_3d = np.clip(emb_3d, -3.5, 3.5)

    return emb_2d, emb_3d, y, class_names


class UMAPWithLegend(ThreeDScene):
    def construct(self):
        # Change dataset_name to: "digits", "wine", "breast_cancer", "iris", or "olivetti"
        dataset_name = os.getenv("DATASET", "olivetti")

        coords_2d, coords_3d, labels, class_names = compute_aligned_umap(dataset_name=dataset_name)

        palette = [
            BLUE, TEAL, GREEN, YELLOW, GOLD,
            RED, MAROON, PURPLE, PINK, ORANGE
        ]

        # 1. Build a 2D Legend and pin it to the top-left corner of the camera frame
        legend_items = VGroup()
        for i, name in enumerate(class_names):
            swatch = Dot(color=palette[i % len(palette)], radius=0.07)
            text = Text(name, font_size=18, color=WHITE)
            row = VGroup(swatch, text).arrange(RIGHT, buff=0.15)
            legend_items.add(row)

        legend_items.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend_box = SurroundingRectangle(
            legend_items, color=GREY_B, fill_color=BLACK, fill_opacity=0.75, buff=0.18, stroke_width=1
        )
        legend = VGroup(legend_box, legend_items).to_corner(UL, buff=0.35)

        # Title badge pinned to top-right
        title = Text(f"UMAP 2D → 3D ({dataset_name})", font_size=24, color=WHITE).to_corner(UR, buff=0.35)

        # Pin UI elements so they do NOT rotate with the 3D camera
        self.add_fixed_in_frame_mobjects(legend, title)

        # 2. Set up 3D Axes & top-down camera
        axes = ThreeDAxes(
            x_range=[-4, 4, 1], y_range=[-4, 4, 1], z_range=[-4, 4, 1],
            x_length=7, y_length=7, z_length=7,
            axis_config={"stroke_opacity": 0.35, "stroke_width": 1.5}
        )
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)
        self.add(axes)

        # 3. Create scatter points
        dots = VGroup(*[
            Dot(
                point=[coords_2d[i, 0], coords_2d[i, 1], 0],
                color=palette[labels[i] % len(palette)],
                radius=0.05,
                fill_opacity=0.85
            )
            for i in range(len(labels))
        ])
        self.add_fixed_orientation_mobjects(*dots)

        self.play(FadeIn(dots, lag_ratio=0.002), FadeIn(legend), FadeIn(title), run_time=1.5)
        self.wait(0.8)

        # 4. Transition camera and points into 3D
        self.move_camera(
            phi=65 * DEGREES,
            theta=-45 * DEGREES,
            run_time=2.5,
            added_anims=[dots[i].animate.move_to(coords_3d[i]) for i in range(len(labels))]
        )

        # 5. Orbit in 3D
        self.begin_ambient_camera_rotation(rate=0.25)
        self.wait(5)
        self.stop_ambient_camera_rotation()
        self.wait(0.5)
