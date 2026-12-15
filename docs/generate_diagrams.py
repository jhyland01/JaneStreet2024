#!/usr/bin/env python3
"""Standalone Keynote/Raschka-style SVG architecture diagram generator.

Generates the pipeline architecture diagram for the Jane Street 2024 Real-Time
Market Data Forecasting repository (`JaneStreet2024`) with zero external
dependencies.

Usage:
    python3 docs/generate_diagrams.py
"""

from __future__ import annotations

import html
import math
import pathlib
from typing import Iterable, List, Optional, Sequence, Tuple


FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"

PALETTE = {
    "io":        ("#E8F1FD", "#3B82F6", "#0F172A"),  # Market data inputs
    "norm":      ("#FEF3C7", "#D97706", "#78350F"),  # Weighted zero-mean R2 metric
    "attn":      ("#D9F5EE", "#0D9488", "#0F172A"),  # Polars lag & split pipeline
    "ffn":       ("#E8EAFC", "#4F46E5", "#0F172A"),  # PyTorch Lightning MLP track
    "accent":    ("#F1E8FF", "#7C3AED", "#2E1065"),  # Bayesian Ridge track
    "highlight": ("#FFEDD5", "#EA580C", "#431407"),  # XGBoost hist track
    "green":     ("#DCFCE7", "#16A34A", "#14532D"),  # Target forecast output
    "slate":     ("#EEF2F6", "#475569", "#0F172A"),  # Wrangling / TSFresh / eval
}

ARROW_MARKERS = {
    "arrow":     "#334155",
    "arrowBlue": "#3B82F6",
    "arrowTeal": "#0D9488",
}


class SVGCanvas:
    """Minimal pure-Python vector canvas for Keynote/Raschka-style diagrams."""

    def __init__(self, width: int, height: int, bg_rx: int = 16):
        self.width = int(width)
        self.height = int(height)
        self.bg_rx = int(bg_rx)
        self.elements: List[str] = []

    def add(self, snippet: str) -> None:
        self.elements.append(snippet)

    def header(self, title: str, subtitle: Optional[str] = None, x: float = 32, y: float = 34) -> None:
        self.text(x, y, title, size=17.5, weight=700, color="#0F172A", anchor="start")
        if subtitle:
            self.text(x, y + 22, subtitle, size=11.5, weight=500, color="#64748B", anchor="start")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 13,
        weight: int = 600,
        color: str = "#0F172A",
        anchor: str = "middle",
    ) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'dominant-baseline="central" font-family="{FONT_STACK}" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">'
            f'{html.escape(content)}</text>'
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        style: str = "slate",
        sublabel: Optional[str] = None,
        rx: float = 8,
        font_size: float = 12.0,
        stroke_width: float = 1.5,
        dashed: bool = False,
        shadow: bool = True,
    ) -> Tuple[float, float, float, float]:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        filt = ' filter="url(#softShadow)"' if shadow else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{dash}{filt}/>'
        )
        cx = x + w / 2.0
        if sublabel:
            self.text(cx, y + h * 0.36, label, size=font_size, weight=600, color=fg)
            self.text(cx, y + h * 0.72, sublabel, size=font_size - 2.2, weight=500, color="#64748B")
        else:
            self.text(cx, y + h / 2.0, label, size=font_size, weight=600, color=fg)
        return (x, y, w, h)

    def container(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: Optional[str] = None,
        badge: Optional[str] = None,
        fill: str = "#F8FAFC",
        stroke: str = "#CBD5E1",
        rx: float = 12,
        dashed: bool = False,
        title_color: str = "#475569",
    ) -> Tuple[float, float, float, float]:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>'
        )
        if title:
            self.text(x + 12, y + 17, title, size=11, weight=700, color=title_color, anchor="start")
        if badge:
            bw = max(42, len(badge) * 6.8 + 14)
            bx = x + w - bw - 10
            by = y + 7
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" '
                f'rx="10" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.text(bx + bw / 2.0, by + 10, badge, size=10.0, weight=700, color=title_color)
        return (x, y, w, h)

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}{m_attr}/>'
        )

    def path(
        self,
        d: str,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{m_attr}/>'
        )

    def elbow(
        self,
        points: Sequence[Tuple[float, float]],
        radius: float = 8.0,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        if len(points) < 2:
            return
        if len(points) == 2:
            self.arrow(
                points[0][0], points[0][1], points[1][0], points[1][1],
                color=color, width=width, dashed=dashed, marker=marker,
            )
            return

        cmds = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
        for i in range(1, len(points) - 1):
            p0, p1, p2 = points[i - 1], points[i], points[i + 1]
            v1 = (p1[0] - p0[0], p1[1] - p0[1])
            v2 = (p2[0] - p1[0], p2[1] - p1[1])
            len1 = math.hypot(*v1)
            len2 = math.hypot(*v2)
            r = min(radius, len1 * 0.45, len2 * 0.45)
            if r < 0.5 or len1 < 1e-6 or len2 < 1e-6:
                cmds.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
                continue
            sx = p1[0] - (v1[0] / len1) * r
            sy = p1[1] - (v1[1] / len1) * r
            ex = p1[0] + (v2[0] / len2) * r
            ey = p1[1] + (v2[1] / len2) * r
            cmds.append(f"L {sx:.1f} {sy:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {ex:.1f} {ey:.1f}")
        cmds.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")
        self.path(" ".join(cmds), color=color, width=width, dashed=dashed, marker=marker)

    def pill_label(
        self,
        cx: float,
        cy: float,
        label: str,
        color: str = "#475569",
        bg: str = "#FFFFFF",
        stroke: str = "#E2E8F0",
    ) -> None:
        w = max(44, len(label) * 6.3 + 16)
        h = 20
        self.add(
            f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h}" '
            f'rx="10" fill="{bg}" stroke="{stroke}" stroke-width="1.0"/>'
        )
        self.text(cx, cy, label, size=10.0, weight=600, color=color)

    def legend(
        self,
        items: Iterable[Tuple[str, str]],
        y: float,
        x: float = 32,
        gap: float = 32,
    ) -> None:
        lx = x
        for st, lbl in items:
            fill, stroke, _ = PALETTE[st]
            self.add(
                f'<rect x="{lx:.1f}" y="{y - 6:.1f}" width="12" height="12" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
            )
            self.text(lx + 18, y, lbl, size=10.5, weight=500, color="#64748B", anchor="start")
            lx += len(lbl) * 6.5 + gap

    def render(self) -> str:
        markers = []
        for mid, col in ARROW_MARKERS.items():
            markers.append(
                f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
                f'      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{col}"/>\n'
                f'    </marker>'
            )
        defs = (
            '  <defs>\n'
            '    <filter id="softShadow" x="-8%" y="-8%" width="116%" height="122%">\n'
            '      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>\n'
            '    </filter>\n'
            + "\n".join(markers)
            + '\n  </defs>'
        )
        bg = (
            f'  <rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" '
            f'rx="{self.bg_rx}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>'
        )
        body = "\n  ".join(self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f'{defs}\n{bg}\n  {body}\n</svg>\n'
        )

    def save(self, path: pathlib.Path) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(), encoding="utf-8")
        return path


def build_janestreet_pipeline(out_path: pathlib.Path) -> None:
    """End-to-end Jane Street 2024 forecasting architecture across all 6 notebooks."""
    c = SVGCanvas(width=1140, height=496)
    c.header(
        "Jane Street Real-Time Market Forecasting Pipeline",
        "Sharded Parquet wrangling · Polars 1-day responder lags · parallel Optuna-tuned models · weighted zero-mean R²",
    )

    cols = [
        (127, "1. Market Data & Wrangling"),
        (373, "2. Preprocessing & Temporal FE"),
        (686, "3. Parallel Model Tracks"),
        (998, "4. Scoring & Forecast"),
    ]
    for cx, title in cols:
        c.text(cx, 92, title, size=11.5, weight=700, color="#334155")

    # ── Col 1: Ingestion & Wrangling (x=32..222, w=190) ──────────────────
    c.container(32, 114, 190, 286, title="Raw Ticks", badge="Parquet")
    c.box(46, 152, 162, 64, "79 Market Features", style="io", sublabel="feature_00 … feature_78")
    c.box(46, 232, 162, 64, "Panel Keys & Weight", style="io", sublabel="date · time · symbol · w")
    c.box(46, 312, 162, 68, "Memory Downcast", style="slate", sublabel="wrangle_data · fp16 / int8")

    # ── Col 2: Preprocessing & TSFresh (x=256..490, w=234) ───────────────
    c.container(256, 114, 234, 180, title="Polars Lag Prep", badge="dt > 1100")
    c.box(270, 152, 206, 56, "1-Day Responder Lags", style="attn", sublabel="responder_0..8_lag_1 / symbol")
    c.box(270, 222, 206, 56, "Chronological Partitions", style="attn", sublabel="train / 5% val Parquet")

    c.container(256, 310, 234, 90, title="TSFresh Exploration", badge="Dask", dashed=True)
    c.box(270, 342, 206, 46, "Rolling Forecast Frames", style="slate", sublabel="1-day lookback feature screen")

    # ── Col 3: Parallel Model Tracks (x=536..836, w=300) ─────────────────
    c.container(536, 114, 300, 286, title="Optuna-Tuned Models", badge="3 tracks")
    c.box(554, 154, 264, 66, "XGBoost Hist Regressor", style="highlight", sublabel="90 feats · hist · reg:squarederror")
    c.box(554, 236, 264, 66, "Bayesian Ridge (3-Fold)", style="accent", sublabel="79 raw feats · CV-weighted blend")
    c.box(554, 318, 264, 66, "PyTorch Lightning MLP", style="ffn", sublabel="88 feats · BN · LeakyReLU · 2038 → 2732")

    # ── Col 4: Evaluation & Forecast (x=888..1108, w=220) ────────────────
    c.container(888, 114, 220, 286, title="Evaluation & Target")
    c.box(904, 154, 188, 66, "Weighted Zero-Mean R²", style="norm", sublabel="1 − Σw(y−ŷ)² / Σwy²", shadow=False)
    c.arrow(998, 220, 998, 245, color="#334155")
    c.box(904, 248, 188, 58, "Holdout & OOF Audit", style="slate", sublabel="per-symbol & date_id ≥ 1600")
    c.arrow(998, 306, 998, 329, color="#334155")
    c.box(904, 332, 188, 52, "responder_6 Forecast", style="green", sublabel="real-time trading target")

    # ── Clean orthogonal connectors (zero crossings) ─────────────────────
    # Col 1 -> Col 2 upper (Polars) & lower (TSFresh)
    c.arrow(222, 204, 253, 204)
    c.arrow(222, 355, 253, 355, color="#64748B", width=1.4, dashed=True)

    # Col 2 upper -> Col 3 three parallel tracks via symmetric smooth bus at x=513
    c.elbow([(490, 204), (513, 204), (513, 187), (551, 187)], radius=7.0)
    c.elbow([(490, 204), (513, 204), (513, 269), (551, 269)], radius=7.0)
    c.elbow([(513, 250), (513, 351), (551, 351)], radius=7.0)

    # Col 3 three tracks -> Col 4 Weighted Zero-Mean R2 via smooth collector bus at x=862
    c.arrow(818, 187, 901, 187)
    c.elbow([(818, 269), (862, 269), (862, 187), (876, 187)], radius=7.0, marker=None)
    c.elbow([(818, 351), (862, 351), (862, 187), (876, 187)], radius=7.0, marker=None)

    # Bottom bypass rail: competition sample weights -> Model training & R2 scoring
    c.elbow(
        [(127, 400), (127, 430), (998, 430), (998, 403)],
        radius=9.0,
        color="#3B82F6",
        width=1.5,
        dashed=True,
        marker="arrowBlue",
    )
    c.arrow(686, 430, 686, 403, color="#3B82F6", width=1.5, dashed=True, marker="arrowBlue")
    c.pill_label(
        410, 430,
        "Sample weights w (training loss & R² metric)",
        color="#1D4ED8",
        bg="#EFF6FF",
        stroke="#BFDBFE",
    )

    # ── Legend ───────────────────────────────────────────────────────────
    c.legend(
        [
            ("io", "Market Input"),
            ("attn", "Polars Lag Prep"),
            ("highlight", "XGBoost Track"),
            ("accent", "Bayesian Ridge"),
            ("ffn", "PyTorch MLP"),
            ("norm", "Weighted R² Metric"),
            ("green", "Target Output"),
        ],
        y=468,
        x=32,
        gap=32,
    )

    c.save(out_path)


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent / "diagrams"
    build_janestreet_pipeline(out_dir / "janestreet_pipeline.svg")
    print(f"Generated diagram in {out_dir}")


if __name__ == "__main__":
    main()
