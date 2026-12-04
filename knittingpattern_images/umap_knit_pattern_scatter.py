import pandas as pd
import plotly.graph_objects as go

# Change this path if needed.
csv_path = "floral_1_umap_rows.csv"

# Set this to your color-number column name, for example "color_number".
# Leave it as None if you don't have one yet.
COLOR_COLUMN = None

df = pd.read_csv(csv_path)
print("Available columns:", df.columns.tolist())

# Shift the minimum x and y values to zero.
df["x"] = df["UMAP2D_1"] - df["UMAP2D_1"].min()
df["y"] = df["UMAP2D_2"] - df["UMAP2D_2"].min()

colors = {1: "#2C282C", 2: "#9A908A"}

if COLOR_COLUMN is None:
    print("No color column selected; displaying all points in gray.")
    point_colors = "#777777"
else:
    color_numbers = pd.to_numeric(df[COLOR_COLUMN], errors="raise")
    point_colors = color_numbers.map(colors)
    if point_colors.isna().any():
        unknown = color_numbers[point_colors.isna()].unique()
        raise ValueError(f"Unknown or missing color numbers: {unknown}")

fig = go.Figure(
    go.Scatter(
        x=df["x"],
        y=df["y"],
        mode="markers",
        marker=dict(color=point_colors, size=8),
        customdata=df[["chart_row", "UMAP2D_1", "UMAP2D_2"]],
        hovertemplate=(
            "Chart row: %{customdata[0]}<br>"
            "Original UMAP 1: %{customdata[1]:.3f}<br>"
            "Original UMAP 2: %{customdata[2]:.3f}<br>"
            "x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>"
        ),
    )
)

fig.update_layout(title="Floral pattern: 2D UMAP", template="plotly_white")
fig.update_xaxes(title="UMAP 1 (shifted)", range=[0, df["x"].max() * 1.05 or 1])
fig.update_yaxes(
    title="UMAP 2 (shifted)",
    range=[0, df["y"].max() * 1.05 or 1],
    scaleanchor="x",
    scaleratio=1,
    constrain="domain",
)
fig.show()