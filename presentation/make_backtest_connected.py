#!/usr/bin/env python3
"""Talk-only drawing of the back-test figure (slide "Do new videos hurt the earlier ones?").

Same data and colours as results/all_videos_view_backtest.png, made by the same script (plot_all_videos_views.py, which
is read here and not changed). Added for the talk: video 4 (the first video whose labels are carried only up to the
plateau point) is the worked example for "within 20% of its
own plateau": its plateau point and the last model are ringed, with the two errors and the relative difference below. The
y axis goes lower to make room for this text.

    python make_backtest_connected.py   ->  figures/talk_backtest_connected.png"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "v2_new_pupil_top_video_scaling" / "scripts" / "plot_all_videos_views.py"
sys.path.insert(0, str(SRC.parent))
code = SRC.read_text(encoding="utf-8")


def swap(old, new):
    global code
    assert code.count(old) == 1, (code.count(old), old)
    code = code.replace(old, new)


swap('for FOCUS in ("main", "fewer", "backtest"):', 'for FOCUS in ("backtest",):')
swap('OUT = c.HERE / "results" / f"all_videos_view_{FOCUS}.png"', 'OUT = TALK_OUT')
swap('    fig.suptitle(TITLE[FOCUS], fontsize=12.5, color=INK, x=0.012, ha="left")',
     '''    ax.set_ylim(bottom=0.52)
    ex = [u for u in units if u.startswith("4_")][0]
    pl_ = pd.read_csv(c.HERE / "results" / "labels_to_plateau.csv").set_index("unit").loc[ex]
    s = series[ex]
    p0 = s[(s.model_unit == ex) & (s.labels_this_video == pl_.labels_at_plateau)].iloc[0]
    p1 = s.iloc[-1]
    e0, e1, col = p0.median_frame_rmse_px, p1.median_frame_rmse_px, VCOL[ex]
    assert abs(e0 - pl_.plateau_median_px) < 0.01, (e0, pl_.plateau_median_px)
    style = dict(fontsize=27, fontweight="bold", color=col, va="center", zorder=9, bbox=dict(fc="white", ec="none", alpha=0.9, pad=3))
    arrow = dict(arrowstyle="-|>", color=col, lw=2.4, mutation_scale=24, shrinkA=2, shrinkB=9)
    yt = 1.62
    for q, text, xt, ha in ((p0, f"own plateau: {e0:.1f} px", p0.x - 0.5, "right"), (p1, f"last model: {e1:.1f} px", p1.x + 0.6, "right")):
        ax.plot([q.x], [q.median_frame_rmse_px], "o", ms=15, mfc="none", mec=col, mew=3, zorder=8)
        ax.annotate("", xy=(q.x, q.median_frame_rmse_px), xytext=(q.x, yt * 1.16), arrowprops=arrow, zorder=8)
        ax.text(xt, yt, text, ha=ha, **style)
    ax.text(p0.x + 0.9, yt, f"video 4:  ({e1:.1f} \u2212 {e0:.1f}) \u00f7 {e0:.1f} = {100 * (e1 / e0 - 1):.0f}%,  under 20%", ha="left", **style)
    ax.set_yticks([1, 10, 100]); ax.get_yticklabels()[0].set_visible(False)
    fig.suptitle(TITLE[FOCUS], fontsize=12.5, color=INK, x=0.012, ha="left")
    fig.canvas.draw()
    H = fig.bbox.height
    print("tick heights (fraction from the top):", [round(1 - ax.transData.transform((0, v))[1] / H, 3) for v in (100, 10)])''')
exec(compile(code, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC), "TALK_OUT": HERE / "figures" / "talk_backtest_connected.png"})
