"""Schematic cross-section of the root, with each tissue coloured by a value.

Useful to show any per-cell-type result on the anatomy: deconvolution fractions, response to a mutant, expression of
a gene. Keys are the labels of the Arabidopsis atlas (`celltype_fine` in integratedV2).

The drawing is a schematic, not to scale. From the outside in, it has:
- lateral root cap (20 cells, optional);
- epidermis (16 cells, alternating an atrichoblast over each cortex cell and a trichoblast over each junction);
- cortex and endodermis (8 cells each);
- pericycle (12 cells: 3 per xylem pole are XPP and the rest PPP);
- stele with a horizontal xylem axis (metaxylem at the centre, protoxylem at the ends), two phloem poles
  (protophloem and phloem cells) and procambium filling the rest.
Cell types of the apex (columella, initials, meristem) do not appear in a mature section and are ignored.

    from deconv import plotting
    plotting.root_section({"Cortex": 0.8, "Xylem Pole Pericycle": 0.6}, absent=["Endodermis"])
    plotting.panels({"scr-4": dict_scr, "shr-2": dict_shr}, absent=["Endodermis"], colorbar_label="signal")
    plotting.from_estimate(est)          # est: cell types × samples, the output of method.estimate(ref, bulk)

Needs matplotlib: `pip install "deconv[plotting]"`.
"""

import warnings

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Wedge
except ImportError as e:  # pragma: no cover
    raise ImportError('deconv.plotting needs matplotlib: pip install "deconv[plotting]"') from e

__all__ = ['root_section', 'panels', 'from_estimate', 'IDENTITY_COLORS', 'REGIONS']

# identity colour per tissue
IDENTITY_COLORS = {
    "Lateral Root Cap": "#e0a020",
    "Trichoblast": "#3d8fe0",
    "Atrichoblast": "#8fbff0",
    "Cortex": "#3fb47c",
    "Endodermis": "#e2468a",
    "Xylem Pole Pericycle": "#c27be0",
    "Phloem pole pericycle": "#9a8ae6",
    "Procambium": "#6a57c9",
    "Metaxylem": "#5d6b8f",
    "Protoxylem": "#8d9ab8",
    "Protophloem": "#b9a6ea",
    "Phloem": "#d8cdf3",
}

# region of the drawing → atlas labels that can colour it, in order of priority
REGIONS = {
    "Lateral Root Cap": ["Lateral Root Cap"],
    "Trichoblast": ["Trichoblast"],
    "Atrichoblast": ["Atrichoblast"],
    "Cortex": ["Cortex"],
    "Endodermis": ["Endodermis"],
    "Xylem Pole Pericycle": ["Xylem Pole Pericycle"],
    "Phloem pole pericycle": ["Phloem pole pericycle"],
    "Procambium": ["Procambium", "Stele (unassigned)"],
    "Metaxylem": ["Metaxylem", "Xylem"],
    "Protoxylem": ["Protoxylem", "Xylem"],
    "Protophloem": ["Protophloem", "Phloem"],
    "Phloem": ["Phloem", "Protophloem"],
}
NOT_DRAWN = {"Distal Columella", "Root Cap Initials", "Meristem", "Meristem (root cap)",
             "Meristem (epidermis)", "LRC (dPCD)", "Stele (unassigned)", "Xylem"}

# radii (arbitrary units; the section is ~320 across)
RINGS = [  # (region or index rule, inner r, outer r, n cells, offset in degrees)
    ("Lateral Root Cap", 147, 159, 20, 0.0),
    ("epidermis", 125, 145, 16, 22.5),
    ("Cortex", 99, 123, 8, 22.5),
    ("Endodermis", 81, 97, 8, 22.5),
    ("pericycle", 66, 79, 12, 0.0),
]


def _cells():
    """List of (region, uncoloured patch). Deterministic: the procambium uses a fixed seed."""
    out = []
    for name, r1, r2, n, off in RINGS:
        w = 360 / n
        for k in range(n):
            c = off + k * w
            if name == "epidermis":
                reg = "Trichoblast" if k % 2 else "Atrichoblast"
            elif name == "pericycle":
                d = min(abs((c + 180) % 360 - 180), abs((c - 180 + 180) % 360 - 180))
                reg = "Xylem Pole Pericycle" if d <= 31 else "Phloem pole pericycle"
            else:
                reg = name
            out.append((reg, Wedge((0, 0), r2 - 0.5, c - w / 2 + 0.8, c + w / 2 - 0.8, width=r2 - r1 - 1)))
    fixed = [(0, 0, 11, "Metaxylem"), (21, 0, 8.5, "Metaxylem"), (-21, 0, 8.5, "Metaxylem"),
             (39, 0, 6.5, "Protoxylem"), (-39, 0, 6.5, "Protoxylem"),
             (0, 41, 7, "Protophloem"), (0, -41, 7, "Protophloem"),
             (12, 44, 5, "Phloem"), (-12, 44, 5, "Phloem"), (12, -44, 5, "Phloem"), (-12, -44, 5, "Phloem")]
    placed = [(x, y, r) for x, y, r, _ in fixed]
    out += [(reg, Circle((x, y), r)) for x, y, r, reg in fixed]
    rng = np.random.default_rng(7)
    for y in np.arange(-58, 59, 10.5):
        for x in np.arange(-58, 59, 10.5):
            px, py = x + rng.uniform(-1.75, 1.75), y + rng.uniform(-1.75, 1.75)
            r = 4.4 + rng.uniform(0, 1.1)
            if np.hypot(px, py) + r > 63:
                continue
            if any(np.hypot(px - qx, py - qy) < r + qr + 1.2 for qx, qy, qr in placed):
                continue
            placed.append((px, py, r))
            out.append(("Procambium", Circle((px, py), r)))
    return out


def _region_value(region, values):
    for label in REGIONS[region]:
        v = values.get(label)
        if v is not None and np.isfinite(v):
            return float(v)
    return np.nan


def root_section(values=None, ax=None, *, cmap="magma_r", norm=None, vmin=None, vmax=None, absent=(),
                 show_root_cap=True, nan_color="#dcdcdc", edgecolor="white", lw=0.8, title=None,
                 colorbar=True, colorbar_label="", legend=False):
    """Draw the section on `ax`. Returns the ScalarMappable (or None in identity mode).

    values: dict {atlas label: number} (or a Series). If None, tissues are coloured by identity.
    absent: tissues that do not exist in the sample (e.g. "Endodermis" in scr/shr): drawn dashed and empty.
    Tissues without a value (or NaN) get `nan_color`.
    norm: any matplotlib Normalize (e.g. TwoSlopeNorm for log2FC). Otherwise Normalize(vmin, vmax).
    """
    ax = ax or plt.gca()
    identity = values is None
    if not identity:
        values = dict(values)
        unknown = set(values) - set(IDENTITY_COLORS) - NOT_DRAWN
        if unknown:
            warnings.warn(f"labels with no region in the section: {sorted(unknown)}")
        if norm is None:
            vs = [v for v in values.values() if v is not None and np.isfinite(v)]
            norm = mcolors.Normalize(vmin if vmin is not None else min(vs), vmax if vmax is not None else max(vs))
        cm = plt.get_cmap(cmap)
    absent = set(absent)
    for region, patch in _cells():
        if region == "Lateral Root Cap" and not show_root_cap:
            continue
        if region in absent:
            patch.set(facecolor="none", edgecolor="#9a9a9a", linestyle=(0, (2, 2)), linewidth=lw)
        else:
            if identity:
                fc = IDENTITY_COLORS[region]
            else:
                v = _region_value(region, values)
                fc = nan_color if np.isnan(v) else cm(norm(v))
            patch.set(facecolor=fc, edgecolor=edgecolor, linewidth=lw)
        ax.add_patch(patch)
    lim = 162 if show_root_cap else 148
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    if legend:
        regions = [r for r in IDENTITY_COLORS if show_root_cap or r != "Lateral Root Cap"]
        handles = [Line2D([], [], marker="s", ls="", ms=9, mfc=IDENTITY_COLORS[r], mec="none", label=r)
                   for r in regions]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    if identity:
        return None
    sm = ScalarMappable(norm=norm, cmap=cm)
    if colorbar:
        ax.figure.colorbar(sm, ax=ax, shrink=0.7, label=colorbar_label)
    return sm


def panels(values_by_panel, *, width=3.6, colorbar_label="", norm=None, vmin=None, vmax=None, **kw):
    """Several sections side by side with one shared colour scale. Returns the figure."""
    values_by_panel = {k: dict(v) for k, v in values_by_panel.items()}
    every = [v for d in values_by_panel.values() for v in d.values() if v is not None and np.isfinite(v)]
    norm = norm or mcolors.Normalize(vmin if vmin is not None else min(every),
                                     vmax if vmax is not None else max(every))
    n = len(values_by_panel)
    fig, axs = plt.subplots(1, n, figsize=(width * n + 0.8, width), squeeze=False)
    sm = None
    for ax, (name, vals) in zip(axs[0], values_by_panel.items()):
        sm = root_section(vals, ax, norm=norm, colorbar=False, title=name, **kw)
    fig.colorbar(sm, ax=axs[0].tolist(), shrink=0.75, label=colorbar_label)
    return fig


def from_estimate(est, samples=None, *, colorbar_label="estimated RNA fraction", cmap="viridis", vmin=0, **kw):
    """One section per sample from the output of `method.estimate(ref, bulk)` (DataFrame cell types × samples).

    samples: columns to draw (by default up to the first 4). They all share the colour scale.
    Other arguments (absent, show_root_cap, vmax, ...) are passed to `root_section`. Returns the figure.
    """
    samples = list(est.columns[:4]) if samples is None else list(samples)
    return panels({s: est[s].to_dict() for s in samples}, colorbar_label=colorbar_label, cmap=cmap, vmin=vmin, **kw)
