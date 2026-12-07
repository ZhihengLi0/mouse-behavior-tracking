"""Local Chinese write-up of remaining_wrong_frames.py (2026-12-04): docs/remaining_wrong_frames_2026-12-04.html.
Tables are filled from results/remaining_wrong/*.csv; the text is fixed. Not part of the public page."""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent
OUT = P / "results" / "remaining_wrong"
DOC = P.parent / "docs" / "remaining_wrong_frames_2026-12-04.html"
FIGS = "../v2_new_pupil_top_video_scaling/results/remaining_wrong/figures/"
NAME = {"teacher": "主动学习平台点", "teacher + repair": "平台点 + 修复（不训练）", "round1_formal": "loop 第一圈", "round1_formal + repair": "第一圈 + 修复",
        "round2_formal": "loop 第二圈", "round2_formal + repair": "第二圈 + 修复", "round3_formal": "loop 第三圈", "round0_noal": "20 帧模型",
        "round1_noal": "直接 loop 第一圈", "round2_noal": "直接 loop 第二圈", "round3_noal": "直接 loop 第三圈", "original_model": "原始模型",
        "round1_every30": "实验一 第一圈", "round1_repaired": "实验二 第一圈", "round1_both": "实验三 第一圈", "round2_both": "实验三 第二圈",
        "round1_reopened": "实验 4c 第一圈", "round2_every30": "实验一 第二圈", "round2_repaired": "实验二 第二圈"}
MAIN = ["teacher", "teacher + repair", "round1_formal", "round1_formal + repair", "round2_formal", "round2_formal + repair", "round3_formal"]
OTHER = ["original_model", "round0_noal", "round1_noal", "round2_noal", "round3_noal", "round1_every30", "round1_repaired", "round1_both", "round2_both", "round1_reopened"]


def nm(k):
    base = k.replace(" + repair", "")
    return NAME.get(k) or (NAME.get(base, base) + (" + 修复" if k.endswith("+ repair") else ""))


def table(head, rows):
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def f(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def extra():
    N = OUT / "noise"
    ln = pd.read_csv(N / "label_noise.csv").set_index("model")
    a = ln.loc["all four models"]; t = ln.loc["teacher"]
    W = pd.read_csv(N / "whole_video_median_with_noise.csv")
    G = pd.read_csv(N / "group_rates_with_noise.csv"); G = G[(G.noise == "1 s") & (G.group == "flagged")]
    Bn = pd.read_csv(N / "design_bins.csv"); A = pd.read_csv(N / "design_summary.csv")
    s1 = 100 * a.s_one_labeling
    t_w = table(["方法", "现在的数 %", "线移 −s 到 +s 的范围 %", "去掉标注噪声后（SIMEX）%", "按概率计数 %", "标注误差按 2 倍算时的范围 %"],
                [[nm(r.model), f(r.hard), f"{f(r.line_plus_s)} 到 {f(r.line_minus_s)}", f(r.simex), f(r.soft),
                  f"{f(W[(W.noise == '2 s') & (W.model == r.model)].line_plus_s.iloc[0])} 到 {f(W[(W.noise == '2 s') & (W.model == r.model)].line_minus_s.iloc[0])}"]
                 for r in W[W.noise == "1 s"].itertuples()])
    t_g = table(["方法", "标出帧（人工标注）", "错帧比例 %", "线移 −s 到 +s %", "离线不到 s 的帧", "线下 10% 到 14% 的帧", "线上 14% 到 18% 的帧"],
                [[nm(r["model"]), int(r["frames"]), f(100 * r["hard"], 1), f"{f(100 * r['line_plus_s'], 1)} 到 {f(100 * r['line_minus_s'], 1)}", int(r["within_s_of_line"]),
                  int(r["below_line_0.10_0.14"]), int(r["above_line_0.14_0.18"])] for _, r in G.iterrows()])
    bz = {"z < 0.25": "z 小于 0.25", "0.25 to 0.5": "0.25 到 0.5", "0.5 to 1 (just below flagging)": "0.5 到 1（差一点被标出）", "1 to 1.5 (just flagged)": "1 到 1.5（刚被标出）", "1.5 to 3": "1.5 到 3", "z > 3": "大于 3"}
    t_b = table(["模型", "信号 z 的档", "占全部帧 %", "人工标注帧", "错帧", "错帧比例 %"],
                [[nm(r.model), bz[r.signal_bin], f(r.share_of_frames_pct), int(r.labeled), int(r.wrong), f(r.rate_pct, 1)] for r in Bn.itertuples()])
    an = {"present (58 flagged + 12 not flagged)": "现在的分配（58 帧标出 + 12 帧没标出）", "plain random": "完全随机抽 70 帧", "Neyman": "最优分配"}
    bins = [c for c in A.columns if c.startswith("n_")]
    t_a = table(["模型", "分配方式", "整段比例的标准误（百分点）", "没标出的帧里抽几帧", "标出的帧里抽几帧"],
                [[nm(r["model"]), an[r["allocation"]], f(r["median_sim_sd_pp"]), f(sum(r[b] for b in bins[:3]), 0), f(sum(r[b] for b in bins[3:]), 0)] for _, r in A.iterrows()])
    return f"""
<h2>8. 标注自身的误差对结果的影响（错帧线仍是 14%）</h2>
<p><b>想法。</b>线不动，但把它假想成可以移动，画出"误差超过线的帧占多少"随线的位置变化的曲线。线附近曲线越陡，贴线的帧越多，人工标注稍有偏差就会让这些帧跨线。</p>
<p><b>标注误差有多大。</b>第二圈检验帧里有 {int(t.pairs)} 帧标过两次（复核前、复核后）。同一帧、同一个模型，两次标注算出的误差值之差：标准差 {f(100 * a.sd_d, 1)}% 眼宽，中位数 {f(100 * a.median_abs_d, 1)}%；换算成一次标注的误差 s ≈ {f(s1, 1)}% 眼宽。平台点模型有 {int(t.crossed_line)} 帧因此跨了线。复核后误差平均低了 {f(-100 * a.mean_d, 1)}% 眼宽。复核不是独立重标，s 可能偏小，所以下面同时给了按 2 倍算的结果。</p>
<img src="{FIGS}label_noise.png">
<img src="{FIGS}line_curve.png">
<p><b>曲线说明什么。</b>没被标出的真值帧里，线在 13% 到 15% 之间时曲线是平的，一帧都没有，所以这部分不受标注误差影响。被标出的帧里曲线在 14% 处有坡度，下面是具体数字：</p>
{t_g}
<p><b>带进整段估计（19 个视频的中位数）。</b></p>
{t_w}
<ul>
<li><b>不确定范围</b>：把线移动 ±s，整段比例的变化在 0.02 到 0.1 个百分点之间；标注误差按 2 倍算，也只有 0.2 到 0.4 个百分点。方法之间的先后顺序不变。</li>
<li><b>净修正</b>：跨线是双向的，大部分互相抵消。去掉标注噪声后的比例和现在的数相差不到 0.02 个百分点，可以不修正。在一个已知答案的模拟里，这个修正也小于随机跨线带来的波动，所以这里不把它当成可靠的修正值。</li>
<li><b>按概率计数</b>：每帧记"误差超过 14% 的概率"而不是 0 或 1，整段中位数只变 0.01 到 0.03 个百分点。对权重很大的单帧有一点用：视频 10 那一帧稳定帧，平台点模型的误差是 14.5%，刚过线。在分层抽样的算法里按 0 / 1 记，它对整段的贡献是约 7.8 个百分点；按概率记是约 5.4 个百分点。跳动变小了，但没有消失，根本原因还是这一帧的权重太大（见第 9 节）。</li>
</ul>
<div class="box"><b>这一节的结论。</b>标注误差对"还剩多少错帧"的影响远小于抽样带来的不确定，也不改变方法的排序。它值得写进方法里，作为一项已经量过的误差来源，但不改变任何主要数字。要把 s 量准，需要 30 到 50 帧贴线的帧独立重标一次。</div>

<h2>9. 更省的抽帧方案（只是设计，还没有抽）</h2>
<p><b>信号。</b>每一帧算一个不需要标注的数 z = fitting 偏差 ÷ 它的阈值 和 PCA 分数 ÷ 它的阈值 里较大的那个。z ≥ 1 就是被标出（fitting + PCA）。按 z 分六档，每档的错帧比例（19 个视频合并；没标出的档只数真值帧）：</p>
{t_b}
<p>错帧集中在 z 大于 3 的档（约 80%）；刚过阈值的档（z 在 1 到 1.5）只有约 1% 到 2% 是错帧。</p>
<p><b>怎么分配。</b>每档抽的帧数 ∝ 这档的帧数 × 对错的拿不准程度（最优分配）。每帧按抽中的概率反过来加权，结果不偏（模拟里偏差小于 0.01 个百分点）。同样每个视频标 70 帧，整段错帧比例的标准误（19 个视频的中位数，模拟 2000 次）：</p>
{t_a}
<img src="{FIGS}design.png">
<ul>
<li>现在的分配把 58 帧花在被标出的帧上，整段比例的标准误约 0.9 个百分点，比完全随机抽还差。</li>
<li>最优分配约 0.4 到 0.5 个百分点，是现在的一半。换句话说，要达到同样的精度，只需要现在约四分之一的标注量。</li>
<li>最优分配里约 50 帧给没被标出的帧，约 15 帧给被标出的帧，并且集中在 z 大于 1.5 的档。</li>
<li>局限：没被标出的档现在一帧错帧都没抽到，它们的错帧比例是按"接近 0"假定的（每档约 0.1% 到 0.25%）。如果实际更高，最优分配会把更多帧给它们。另外现在的分配还有另一个用途：在被标出的帧上逐帧比较不同模型，这一点最优分配做不到同样好。</li>
</ul>
<div class="box"><b>如果要补标。</b>已有的 70 帧可以继续用，每帧的抽中概率都有记录。最划算的补法是只在没被标出的帧里按 z 分档再抽：每个视频约 15 到 20 帧，19 个视频合起来约 300 帧。</div>
"""


def compare_section():
    """Section 10: every estimator on the same footing, the checks, and the estimate drawn in page Figure 9-38."""
    A = pd.read_csv(OUT / "algorithm_comparison.csv").set_index("estimator")
    C = pd.read_csv(OUT / "algorithm_checks.csv").set_index("check").value
    B = pd.read_csv(OUT / "by_layers.csv")
    GL = pd.read_csv(OUT / "groups_against_layers.csv")
    FW = pd.read_csv(OUT / "flagged_group_weighting_check.csv")
    H = pd.read_csv(OUT / "same_rate_across_videos_check.csv")
    T3 = pd.read_csv(OUT / "three_groups_by_video.csv")
    zh = {"stratified sample": "分层抽样（网页图 9-37）", "truth frames": "只数 70 帧真值帧", "groups, own rates": "标出 / 没标出两组，本视频的比例",
          "groups, corrected": "两组 + 标注误差修正", "groups, pooled rates": "两组，19 个视频合并的比例", "lower limit (flagged frames only)": "只算被标出的帧（下限）",
          "by layers (sample + truth frames), corrected": "五层 + 真值帧 + 标注误差修正（网页图 9-38）"}
    need = {"stratified sample": "只靠层内随机抽样，没有别的假定；稳定层 12 帧代表整段约 93%", "truth frames": "最后 20% 的帧代表整段；不用标出信息",
            "groups, own rates": "组内的标注帧能代表这一组。标出组不成立：帧不是按比例抽的（检查 B）", "groups, corrected": "同上",
            "groups, pooled rates": "各视频组内比例相同。不成立（检查 C）", "lower limit (flagged frames only)": "不是整段的估计，没标出的帧不算",
            "by layers (sample + truth frames), corrected": "每一层里最后 20% 的错帧比例和整段相同"}
    order = ["stratified sample", "truth frames", "groups, own rates", "groups, corrected", "by layers (sample + truth frames), corrected", "groups, pooled rates", "lower limit (flagged frames only)"]
    rows = [[zh[k], int(A.videos_covered[k]), f(A.sample_videos_one_frame_pp_median[k]), f(A.sample_videos_standard_error_pp_median[k]),
             f(A.sample_videos_interval_width_pp_median[k]), need[k]] for k in order if k in A.index]
    F = ["original_model", "round0_noal", "round1_noal", "round2_noal", "round3_noal", "teacher", "round1_formal", "round2_formal", "round3_formal"]
    Bf = B[B.model.isin(F)].merge(GL, on=["video", "model", "layers_corrected_pct"], how="left")
    Bf["model"] = pd.Categorical(Bf.model, F)
    brow = [[int(r.video), nm(str(r.model)), f(r.layers_sample_only_pct), f(r.groups_corrected_pct), f(r.layers_corrected_pct), f"{f(r.layers_corrected_lo)} 到 {f(r.layers_corrected_hi)}",
             f"{r.label_noise_correction_pp:+.3f}", f"{f(r.layers_line_plus_s_pct)} 到 {f(r.layers_line_minus_s_pct)}"] for r in Bf.sort_values(["video", "model"]).itertuples()]
    fw = FW.reindex(FW.difference_pp.abs().sort_values(ascending=False).index).head(8)
    frow = [[int(r.video), nm(r.model), f(r.flagged_share_pct), f"{f(r.rate_all_labeled_pct, 1)}（{int(r.all_labeled_flagged_frames)} 帧）",
             f"{f(r.rate_weighted_by_design_pct, 1)}（{int(r.sample_flagged_frames)} 帧）", f"{r.difference_pp:+.2f}"] for r in fw.itertuples()]
    hrow = [[nm(r.model), int(r.videos_with_10_or_more_flagged_labels), f"{f(r.lowest_video_rate_pct, 0)} 到 {f(r.highest_video_rate_pct, 0)}", f"{r.p_value:.4f}"] for r in H.itertuples()]
    return f"""
<h2>10. 各算法全面对比，和网页图 9-38 现在用的算法（12-04 夜）</h2>
<p><b>结论。</b>之前的"标出 / 没标出两组"算法在标出组里有偏差，不是最好的；网页图 9-38 改用"五层 + 真值帧 + 标注误差修正"。在现有标注下，它是几种算法里唯一同时满足三条的：层内的帧是随机抽的（没有抽样偏差）、一帧的影响在 1.1 到 1.3 个百分点、所有帧都算进去。它只能用在做过整段抽样的视频上（现在 4 个，视频 16、18 标完后 6 个）；其余视频仍只有两组算法和真值帧。</p>
{table(["算法", "能用的视频数", "一帧从对变错，结果最多变（百分点）", "标准误（百分点）", "95% 区间宽度（百分点）", "依赖的假定"], rows)}
<p class="note">后三列是 4 个抽样视频、除原始模型外八个模型的中位数。标准误用同一套假定的比例算（各算法可比），不是各自数据里的比例。</p>
<h3>检查 B：标出组里的帧不是按比例抽的（两组算法的问题）</h3>
<p>一个模型标出的人工标注帧，来自整段抽样的各层和各种检验帧，被标出阶段多的帧抽得多。把每一帧各算一次，和按抽样设计加权相比，整段估计的差别：中位数 {C["flagged group, all labeled minus weighted by design, whole-video pp: median"]:+.3f} 个百分点，最大 {f(C["flagged group, all labeled minus weighted by design, whole-video pp: largest absolute"])}。训练过几圈的模型差别小；标出帧多的模型（平台点在视频 15、20 帧模型）偏高。原始模型不在抽样分层里，偏差最大：两组算法和五层算法最多差 {f(C["groups (own rates, corrected) minus by layers (corrected), pp: largest absolute"])} 个百分点（视频 15：17.3% 对 4.8%，真值帧 0/70）。</p>
{table(["视频", "模型", "标出率（fitting + PCA）%", "标出帧错帧比例：每帧算一次", "按抽样设计加权", "整段估计相差（百分点）"], frow)}
<h3>检查 A：没标出的帧再分两组</h3>
<p>把没被这个模型标出的帧分成"被链上别的模型标出过"和"谁都没标出"两组（19 个视频、平台点和三圈）。前一组的错帧比例约 1% 到 2%，后一组约 0.1%。三组和两组的整段估计：中位差 {C["three groups minus two groups, pp: median"]:+.4f} 个百分点，平均 {T3.difference_pp.mean():+.3f}，最大 {f(C["three groups minus two groups, pp: largest absolute"])}。差别小，方向是两组算法略低。</p>
<h3>检查 C：各视频的比例不能合并</h3>
<p>标出帧里的错帧比例在视频之间差别很大，卡方检验都拒绝"各视频相同"。所以"19 个视频合并的比例"虽然标准误最小，但对单个视频有偏：和本视频比例的估计相差中位 {f(C["own rates minus pooled rates, pp: median absolute"])}、最大 {f(C["own rates minus pooled rates, pp: largest absolute"])} 个百分点。</p>
{table(["模型", "视频数（标出帧 ≥ 10）", "各视频标出帧错帧比例 %", "p 值"], hrow)}
<h3>检查 D：标注误差修正的大小</h3>
<p>公式：修正后的比例 = 2 × 直接数 − 按概率数（每帧记 Φ((误差 − 0.14) / s)，s = 0.0092）。修正量按模型、标出 / 没标出两类，用全部视频的标注帧一起算。两组算法上（19 个视频）：中位绝对值 {f(C["label-noise correction, pp: median absolute"], 3)}、最大 {f(C["label-noise correction, pp: largest absolute"], 3)} 个百分点。五层算法的 36 根柱：{B[B.model.isin(F)].label_noise_correction_pp.min():+.3f} 到 {B[B.model.isin(F)].label_noise_correction_pp.max():+.3f}。很小，但原理上是去掉标注误差带来的系统偏差，作为固定一步保留。修正量如果只用 4 个抽样视频按层来算，会到 0.1 到 0.2 个百分点，其中大部分来自视频 10 贴线的那一帧，所以改用全部视频的帧。</p>
<h3>网页图 9-38 的数（五层 + 真值帧 + 修正）</h3>
{table(["视频", "模型", "分层抽样（图 9-37）%", "两组 + 修正 %", "五层 + 真值帧 + 修正 %", "95% 区间", "修正量（百分点）", "线移动 ±s 的范围 %"], brow)}
<p class="note">还能更好的地方：稳定层每个视频只有 70 到 81 帧，区间上限约 5% 就是这么来的；在从没被标出的帧里按整段随机补抽（19 个视频约 300 帧）能把上限降到约 1%，也能去掉"最后 20% 代表整段"这个假定。</p>
"""


def main():
    R = pd.read_csv(OUT / "per_video_method.csv")
    E = pd.read_csv(OUT / "per_frame.csv.gz")
    G = pd.read_csv(OUT / "group_rates_pooled.csv")
    U = pd.read_csv(OUT / "unflagged_check.csv")
    T = pd.read_csv(OUT / "estimator_test.csv")
    B = pd.read_csv(OUT / "best_per_video.csv")
    n_lab = E.drop_duplicates(["video", "frame"]).shape[0]
    by_set = E.drop_duplicates(["video", "frame"])["set"].value_counts()
    rows = []
    for k in MAIN + OTHER:
        g = R[R.model == k]
        if g.empty:
            continue
        rows.append([nm(k), g.video.nunique(), f"{int(g.truth_wrong.sum())} / {int(g.truth_frames.sum())}", f(g.groups_local_pct.median()),
                     f"{f(g.groups_local_pct.min())} 到 {f(g.groups_local_pct.max())}", f(g.groups_pooled_pct.median()), f(g.lower_pooled_pct.median()), f(g.flagged_pct.median())])
    t_across = table(["方法", "视频数", "真值帧错帧", "整段估计中位数 %（本视频）", "范围 %", "整段估计中位数 %（合并）", "下限中位数 %", "标出率中位数 %（fitting + PCA）"], rows)
    b = B[B.estimate == "groups_local_pct"].set_index("video")
    piv = R.pivot(index="video", columns="model", values="groups_local_pct")
    rows = [[v] + [f(piv.loc[v, k]) for k in MAIN] + [f(b.lowest_pct[v]), "；".join(nm(x) for x in b.models_at_lowest[v].split("; ")) if v != 16 else "多个方法并列"] for v in piv.index]
    rows.append(["<b>中位数</b>"] + [f"<b>{f(piv[k].median())}</b>" for k in MAIN] + [f"<b>{f(b.lowest_pct.median())}</b>", ""])
    t_video = table(["视频"] + [nm(k) for k in MAIN] + ["最低 %", "达到最低的方法"], rows)
    s = R[R.sample_pct.notna() & R.model.isin(["teacher", "round1_formal", "round3_formal", "round0_noal", "round3_noal"])]
    t_cmp = table(["视频", "方法", "算法 2 分层抽样 %（区间）", "算法 3 本视频 %", "算法 3 合并 %", "算法 1 真值帧 %"],
                  [[int(a.video), nm(a.model), f"{f(a.sample_pct)}（{f(a.sample_lo, 1)} 到 {f(a.sample_hi, 1)}）", f(a.groups_local_pct), f(a.groups_pooled_pct), f(a.truth_pct)] for a in s.itertuples()])
    g = G[G.model.isin(["teacher", "teacher + repair", "round1_formal", "round2_formal + repair", "round3_formal"])]
    gn = {"flagged": "标出", "not flagged": "没标出（真值帧 + 稳定帧抽查）", "repaired": "修好的", "still flagged": "没修好仍标出", "other flagged": "标出但通过验收或判闭眼"}
    t_rate = table(["方法", "组", "人工标注帧", "错帧", "错帧比例 %"], [[nm(a.model), gn[a.group], int(a.n), int(a.x), f(a.wrong_pct, 1)] for a in g.itertuples()])
    rows = []
    for k in MAIN:
        gg = R[R.model == k]
        rows.append([nm(k), f(gg.groups_pooled_pct_thr10.median()), f(gg.groups_pooled_pct.median()), f(gg.groups_pooled_pct_thr20.median()),
                     int(gg.truth_wrong_thr10.sum()), int(gg.truth_wrong.sum()), int(gg.truth_wrong_thr20.sum()), int(gg.truth_near_line.sum())])
    t_thr = table(["方法", "线 = 10% 时中位数 %", "线 = 14%", "线 = 20%", "真值帧错帧（10%）", "（14%）", "（20%）", "真值帧里 13% 到 15% 之间的帧"], rows)
    u = U[U.model.isin(["teacher", "round1_formal", "round3_formal"])]
    t_un = table(["方法", "哪批帧", "没标出的人工标注帧", "错帧", "比例 %"], [[nm(a.model), "真值帧" if a.truth else "其他批次（按标出情况抽的）", int(a.frames), int(a.wrong), f(a.wrong_pct)] for a in u.itertuples()])
    en = {"zero labels": "本视频 0 帧：直接用其他视频的比例", "n labels": "只用本视频的 n 帧", "n + prior 10": "本视频 n 帧 + 其他视频的比例（权重 10 帧）"}
    tt = T[T.model.isin(["teacher", "round1_formal", "round3_formal"]) & T.estimator.isin(en) & T.labels_on_this_video.isin([0, 5, 10])]
    t_est = table(["模型", "本视频标几帧", "估计方法", "参与的视频", "平均误差（整段的百分点）", "最大误差"],
                  [[nm(a.model), int(a.labels_on_this_video), en[a.estimator], int(a.videos), f(a.mean_error_whole_video_pp), f(a.max_error_whole_video_pp)] for a in tt.itertuples()])
    med = {k: R[R.model == k].groups_local_pct.median() for k in MAIN}
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>每个视频还剩多少错帧（2026-12-04）</title>
<style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1080px;margin:2em auto;padding:0 1.2em;line-height:1.7;color:#222}}
h1{{font-size:1.5em}}h2{{font-size:1.2em;margin-top:2em;border-bottom:1px solid #ddd;padding-bottom:.2em}}table{{border-collapse:collapse;margin:.8em 0;font-size:.9em}}
td,th{{border:1px solid #ccc;padding:.3em .6em;text-align:left;vertical-align:top}}th{{background:#f4f4f4}}img{{max-width:100%;border:1px solid #ddd;margin:.6em 0}}
.box{{background:#f6f8fa;border-left:4px solid #1f5fa8;padding:.6em 1em;margin:1em 0}}.warn{{border-left-color:#b00020}}code{{background:#f0f0f0;padding:0 .3em}}</style></head><body>
<h1>每个视频还剩多少错帧，哪种方法最低</h1>
<p>2026-12-04，本地文档，未放上网页。脚本：<code>scripts/remaining_wrong_frames.py</code>、<code>remaining_wrong_estimators.py</code>、<code>remaining_wrong_figures.py</code>；结果：<code>results/remaining_wrong/</code>。</p>

<div class="box"><b>结论</b>
<ul>
<li>主动学习平台点的模型，整段视频估计还有约 {f(med['teacher'])}% 的错帧（19 个视频的中位数，范围 {f(piv['teacher'].min())}% 到 {f(piv['teacher'].max())}%）。</li>
<li>只做修复、不重新训练，降到约 {f(med['teacher + repair'])}%。</li>
<li>loop 第一圈之后降到约 {f(med['round1_formal'])}%。第二、三圈和第一圈差不多（{f(med['round2_formal'])}%、{f(med['round3_formal'])}%）。</li>
<li>目前最低的是"loop 第二圈 + 修复"，中位数约 {f(med['round2_formal + repair'])}%；"第一圈 + 修复"是 {f(med['round1_formal + repair'])}%。这几种方法之间的差别在 0.1 个百分点上下，现有标注分不出谁更低。</li>
<li>每个视频取各方法里最低的那个，中位数是 {f(b.lowest_pct.median())}%，范围 {f(b.lowest_pct.min())}% 到 {f(b.lowest_pct.max())}%。这个数偏乐观，因为是从很多带噪声的估计里挑最小的。</li>
<li>这些数字都假定"没被标出的帧基本不出错"。真值帧支持这一点（约 1300 帧没标出的真值帧里错 0 到 1 帧），但真值帧只在视频最后 20%；4 个视频的稳定帧抽查里（48 帧）有 1 帧贴线的错帧。这是目前最大的不确定来源，见第 5 节。</li>
</ul></div>

<h2>1. 基本信息</h2>
<table>
<tr><th>视频</th><td>全部 19 个视频（0 到 18）。</td></tr>
<tr><th>错帧</th><td>整帧已标注点误差的均方根 ÷ 眼宽 &gt; 0.14。和网页一致，没有改。</td></tr>
<tr><th>用到的人工标注</th><td>共 {n_lab} 帧，每帧只用一次：真值帧 {by_set.get('truth', 0)} 帧（每个视频 70 帧，在视频最后 20% 里等间隔取，不依赖任何模型）；整段抽样 {by_set.get('sample', 0) + by_set.get('sample_E', 0)} 帧（视频 9、10、15、17）；最终 loop 的检验帧 {by_set.get('final', 0)} 帧；第二、三圈检验帧 {by_set.get('turn2', 0) + by_set.get('turn3', 0)} 帧；早先实验的盲测帧 {by_set.get('blind', 0) + by_set.get('supplement', 0)} 帧（视频 1、6、8、15）。</td></tr>
<tr><th>比较的方法</th><td>原始模型、20 帧模型、主动学习平台点、平台点 + 修复、实验一 / 二 / 三 / 4c、最终 loop 三圈、各圈 + 修复、直接 loop 三圈。每种方法只在跑过它的视频上算，表里写了视频数。</td></tr>
<tr><th>模型的预测</th><td>全部用已经存好的整段预测和修复后的坐标，没有跑任何训练或预测。</td></tr>
</table>

<h2>2. 四种算法</h2>
<table>
<tr><th>算法</th><th>分子</th><th>分母</th><th>特点</th></tr>
<tr><td>1 真值帧直接数</td><td>错的真值帧</td><td>70 帧真值帧</td><td>帧的选取不依赖模型；只代表视频最后 20%；多数视频是 0，分不出方法。</td></tr>
<tr><td>2 分层抽样</td><td colspan="2">每层的帧数 × 抽查里错的比例，各层相加 ÷ 全部帧（网页图 9-37）</td><td>只有 4 个视频；稳定帧只抽 12 帧，区间很宽。</td></tr>
<tr><td>3 按组加权（主要算法）</td><td colspan="2">各组"占整段的比例 × 组内人工标注帧里错的比例"相加。组：标出（fitting + PCA）/ 没标出；带修复的方法再分成 修好的 / 没修好仍标出 / 标出但通过验收或判闭眼 / 没标出。</td><td>19 个视频都能算。"没标出"组用真值帧和整段抽样里的稳定帧合在一起数（其他批次是按标出情况抽的）。两个版本：组内比例只用本视频的帧；或 19 个视频合并。</td></tr>
<tr><td>4 下限</td><td colspan="2">算法 3 去掉"没标出"那一组</td><td>只算已经找到的错帧，是下限。</td></tr>
</table>

<h2>3. 各方法跨视频的结果</h2>
{t_across}
<p>"本视频"= 组内错帧比例只用这个视频自己的标注帧；"合并"= 用 19 个视频合起来的比例，只有各组占比按视频算。实验一的检验帧附近有它自己的训练帧，数字偏低，不参与"最低"的比较。</p>
<img src="{FIGS}across_videos_local.png">
<img src="{FIGS}across_videos_pooled.png">
<p>和平台点成对比较（同一批视频，算法 3 本视频版）：平台点 + 修复在 19 个视频里 18 个更低；loop 第一圈 17 个更低、1 个更高；第二圈 + 修复 17 个更低、2 个更高；第三圈 17 个更低、1 个更高。直接 loop 第三圈只有 6 个视频，中位数 {f(R[R.model == 'round3_noal'].groups_local_pct.median())}%。完整表在 <code>paired_against_teacher.csv</code>。</p>

<h2>4. 每个视频的结果和最低值</h2>
{t_video}
<img src="{FIGS}per_video.png">
<p>单位都是 %（算法 3 本视频版）。视频 16 是 0，是因为它的检验帧里被标出的帧恰好没有错帧，不代表整段真的没有错帧。"最低"一栏是从多个带噪声的估计里挑最小的，偏乐观。</p>

<h2>5. 检查：这些数靠不靠得住</h2>
<p><b>和分层抽样（算法 2）对照。</b>在有整段抽样的 4 个视频上，算法 3 和算法 2 大体一致，多数相差在 0.5 个百分点以内；算法 1（真值帧）多数是 0，明显偏低。</p>
{t_cmp}
<p><b>各组的错帧比例（19 个视频合并）。</b></p>
{t_rate}
<div class="box warn"><b>最大的不确定：没被标出的帧里有多少错帧。</b>
{t_un}
<ul>
<li>真值帧里没被标出的帧几乎不出错（约 1300 帧里 0 到 1 帧，95% 上限约 0.3%）。</li>
<li>其他批次里没被这个模型标出的帧，约 2% 是错帧。但这些帧是按"被别的模型标出过"或"两个模型预测相差大"抽出来的，本来就偏难，所以 2% 是偏高的。</li>
<li>没标出的帧占整段的 97% 以上，它的错帧比例是 0% 还是 1%，整段结果就差 1 个百分点，比各方法之间的差别还大。</li>
<li>另外，fitting 和 PCA 的阈值是在真值帧上定的，所以真值帧对"没标出的帧是否可靠"不算完全独立的检验。</li>
<li>要把这一项定下来，需要在没被标出的帧里完全随机抽一批帧来标（不看任何模型），19 个视频合起来约 300 帧，就能把上限压到 1% 左右。</li>
</ul></div>
<p><b>换阈值。</b>错帧线从 14% 换成 10% 或 20%，方法的先后顺序基本不变。真值帧里没有误差在 13% 到 15% 之间的帧，所以真值帧上的错帧数对线的位置不敏感。</p>
{t_thr}
<img src="{FIGS}error_curve.png" style="max-width:640px">

<h2>6. 新的尝试：用最少的人工估计一个视频的错帧比例</h2>
<p><b>想法。</b>整段错帧比例 ≈ 标出率 × 标出帧里的错帧比例。标出率不需要人工（模型预测完就有）。需要人工的只有"标出帧里的错帧比例"。这个比例在不同视频之间差别不算大，所以可以借用其他视频的结果，再用本视频的少量标注修正：</p>
<p style="margin-left:2em">本视频的比例 =（本视频抽查里错的帧数 + m × 其他视频的比例）÷（本视频抽查帧数 + m），m 取 10。</p>
<p><b>怎么测试。</b>每个视频把它已标注的标出帧随机分成两部分：一部分当"抽查"（n 帧），其余的当"参考答案"（至少 10 帧）。比较估计值和参考答案，重复 500 次，再对视频取平均。误差换算成整段视频的百分点。</p>
{t_est}
<img src="{FIGS}estimator_test.png">
<ul>
<li>一帧都不标、直接用其他视频的比例：平台点模型平均差约 0.6 个百分点，loop 之后的模型约 0.17 个百分点。</li>
<li>每个视频只标 5 帧标出帧并结合其他视频的比例：误差约 0.5 和 0.16 个百分点，比只用这 5 帧（0.7 和 0.29）准。</li>
<li>标到 20 帧时，结合与不结合差不多。也就是说，这个办法在"每个视频只肯标几帧"时才有用。</li>
<li>参考答案本身只有十几帧，带有噪声，所以表里的误差是偏大的估计。</li>
</ul>
<div class="box"><b>能不能当文章的创新点。</b>
<ul>
<li>文献里没有找到完全一样的做法：动物姿态估计的论文一般只报测试帧上的误差，不估计"整段视频的错帧比例"；最接近的是遥感里的分层抽样精度评估，和机器学习里"用少量标注加模型信号估计准确率"的方法（prediction-powered inference、active testing）。这只是我这次查到的范围，不能说领域里一定没有。</li>
<li>可以写成的说法：给一个新视频，不标或只标几帧被标出的帧，就能给出整段错帧比例和区间。</li>
<li>现在还不能写的原因：(1) 没标出的帧的错帧比例还没有独立的随机样本，见第 5 节；(2) 测试用的参考答案帧数少；(3) 只在同一个实验室、三只老鼠的 19 个视频上测过。</li>
<li>要补的实验：在没被标出的帧里随机抽约 300 帧来标；每个视频再随机抽 20 到 30 帧标出帧作为干净的参考答案。两项都只需要标注，不需要训练。</li>
</ul></div>

<h2>7. 文献里怎么统计这类指标</h2>
<table>
<tr><th>做法</th><th>谁在用</th><th>和我们的关系</th></tr>
<tr><td>failure rate：归一化误差超过阈值的图片比例（误差 ÷ 两眼距离 &gt; 0.08 或 0.10）</td><td>人脸关键点（Wu 2018 等）</td><td>我们的错帧比例就是这个量，长度换成眼宽，阈值 0.14。</td></tr>
<tr><td>PCK：误差小于某个身体长度的一定比例算对</td><td>DANNCE 2021、Horse-10 2021、人体姿态 PCKh</td><td>DANNCE 还报"所有点都对的帧占全部帧的比例"，和我们按整帧判对错一致。</td></tr>
<tr><td>误差分位数、"百分之几的帧误差小于 X"</td><td>SLEAP 2022、Anipose 2021</td><td>对应第 5 节的误差曲线。</td></tr>
<tr><td>测试帧上的平均误差</td><td>DeepLabCut 2018、Deep Graph Pose 2020</td><td>测试帧是从已标注帧里随机留出的，不代表整段视频。</td></tr>
<tr><td>被标出的点占全部点的比例（不需要标注）</td><td>Lightning Pose 2024</td><td>对应我们的标出率，但它不换算成错帧比例。</td></tr>
<tr><td>分层随机抽样 + 按面积加权 + 置信区间</td><td>遥感地图精度评估（Olofsson 2014）</td><td>算法 2、3 用的就是这个思路。</td></tr>
<tr><td>少量标注 + 模型信号估计准确率</td><td>Prediction-powered inference 2023、Active testing 2021</td><td>第 6 节的尝试属于这一类。</td></tr>
</table>
<p>文献提醒的几个问题，和我们遇到的一样：测试帧不代表整段视频；只抽查被标出的帧得到的是"标出帧里的错帧比例"，不是整段比例；贴着阈值的帧对标注的小改动很敏感（视频 10 的那一帧）；每个视频几十帧时区间很宽，应该报每个视频的数再取中位数。文献里的具体数值没有逐条核对原文。</p>

{extra()}
{compare_section()}
<h2>11. 文件</h2>
<ul><li><code>per_video_method.csv</code>：每个视频 × 每种方法的全部估计和区间。</li><li><code>best_per_video.csv</code>、<code>across_videos.csv</code>、<code>paired_against_teacher.csv</code>。</li>
<li><code>group_rates_pooled.csv</code>、<code>group_counts_by_video.csv</code>、<code>group_shares.csv</code>、<code>unflagged_check.csv</code>。</li><li><code>estimator_test.csv</code>、<code>estimator_test_by_video.csv</code>。</li><li><code>per_frame.csv.gz</code>：每个模型在每一帧人工标注上的误差。</li><li><code>noise/</code>：标注误差、曲线、修正前后对照、抽样分配（脚本 <code>threshold_noise.py</code>）。</li></ul>
</body></html>"""
    DOC.write_text(html, encoding="utf-8")
    print("wrote", DOC)


if __name__ == "__main__":
    main()
