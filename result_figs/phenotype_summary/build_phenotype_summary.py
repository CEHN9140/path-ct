"""Summarize reviewed pathology, TCIA imaging annotations and existing TIL maps."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent
IMAGES = RESULTS / "phenotype_image_review"
REGIONS = RESULTS / "phenotype_region_validation"
OUTPUT = BASE / "outputs"
GROUPS = [f"Subtype {letter}" for letter in "ABCDE"]
PATHOLOGY = {
    "组织结构": ["巢状", "腺泡状", "管状", "实性片状", "乳头样", "其他"],
    "细胞形态": ["透明胞质", "嗜酸性胞质", "混合型", "其他"],
    "血管结构": ["丰富细密网络", "稀疏网络", "散在血管"],
    "间质丰富度": ["少", "中", "多"],
    "纤维化": ["见到", "未见"],
    "坏死": ["见到", "未见"],
}
TCIA = {
    "WellDefinedMargin": ("边界", {True: "清晰", False: "不清晰"}),
    "SolidComposition": ("成分", {True: "实性", False: "囊性"}),
    "GrowthPattern": ("生长方式", {
        "Entirely Endophytic": "完全内生", "<50% exophytic": "外生不足50%", ">= 50% exophytic": "外生至少50%",
    }),
    "Necrosis": ("实性肿瘤坏死", {
        "0% (no necrosis)": "0%", "1-33% present": "1–33%", "34-66% present": "34–66%", "67-100% present": "67–100%",
    }),
}
CT_REVIEW = {
    "形态": ["规则", "不规则", "分叶"],
    "灰度均匀程度": ["相对均匀", "不均匀"],
    "低密度区": ["见到", "未见"],
}
REVIEW_LEVELS = ["专业判读", "探索性观察"]
TUMOR = ["肿瘤", "混合且肿瘤可辨"]
IDENTITIES = TUMOR + ["疑似正常组织", "非肿瘤", "混合且肿瘤不可辨", "无法判定"]


def review_table(filename, initial, keys):
    path = BASE / filename
    if not path.exists():
        initial.to_csv(path, index=False, encoding="utf-8-sig")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if table.duplicated(keys).any() or set(map(tuple, table[keys].to_numpy())) != set(map(tuple, initial[keys].to_numpy())):
        raise ValueError(f"{filename} 的行标识必须与原始模板一致")
    return table


def patient_presence(records, field, categories, multiple=False):
    values = records.set_index("patient_id")[field].replace({"": pd.NA, "无法评估": pd.NA}).dropna()
    allowed = set(categories) | ({"其他"} if multiple else set())
    if multiple:
        valid = values.str.split("|").map(lambda parts: set(part.strip() for part in parts) <= allowed)
    else:
        valid = values.isin(categories)
    if not valid.all():
        raise ValueError(f"{field} 出现未知填值: {values[~valid].unique()}")
    # Collapse all assessed regions to one row per patient for each feature.
    presence = pd.DataFrame({
        category: values.map(
            lambda value: category in [part.strip() for part in value.split("|")] if multiple else value == category
        ).groupby(level=0).any()
        for category in categories
    })
    if categories == ["见到", "未见"]:
        presence["未见"] = ~presence["见到"]
    return presence


def add_prevalence(rows, source, field, flags, cohort):
    for category, assessed in flags.items():
        by_patient = cohort.join(assessed.rename("present"))
        for group, members in by_patient.groupby("subtype"):
            n = members.present.count()
            count = int(members.present.eq(True).sum())
            rows.append((source, field, category, group, count, n, len(members), count / n if n else np.nan))


def add_continuous(rows, source, metric, values, cohort):
    for group, members in cohort.join(values.rename("value")).groupby("subtype"):
        assessed = members.value.dropna()
        rows.append((source, metric, group, len(assessed), len(members),
                     assessed.median() if len(assessed) else np.nan,
                     assessed.quantile(.25) if len(assessed) else np.nan,
                     assessed.quantile(.75) if len(assessed) else np.nan))


def save_figure(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def plot_heatmap(prevalence, continuous, sizes):
    # In the figure, use expert readings for imaging and specialist readings for H&E.
    ct = prevalence.loc[prevalence.source.eq("TCIA专家影像")]
    path = prevalence.loc[prevalence.source.eq("病理专业判读")]
    panels = [(ct, "a", "TCIA 患者级专家影像记录"), (path, "b", "采样视野病理表型 · 专业判读")]
    fig = plt.figure(figsize=(7.2, 9.6), layout="constrained")
    grid = fig.add_gridspec(4, 2, width_ratios=[23, 1], height_ratios=[len(ct) / 5, len(path) / 5, 1.7, 1.7])
    palette = plt.colormaps["Blues"].with_extremes(bad="#eceef0")
    for row, (frame, letter, title) in enumerate(panels):
        ax = fig.add_subplot(grid[row, 0])
        cax = fig.add_subplot(grid[row, 1])
        cols = ["field", "category"]
        order = pd.MultiIndex.from_frame(frame[cols].drop_duplicates())
        ratio = frame.pivot(index=cols, columns="subtype", values="proportion").reindex(index=order, columns=GROUPS)
        counts = frame.pivot(index=cols, columns="subtype", values="positive_n").reindex_like(ratio)
        totals = frame.pivot(index=cols, columns="subtype", values="available_n").reindex_like(ratio)
        im = ax.imshow(ratio, cmap=palette, vmin=0, vmax=1, aspect="auto")
        fig.colorbar(im, cax=cax, format=PercentFormatter(1), ticks=[0, .5, 1])
        for i, j in np.ndindex(ratio.shape):
            label = f"{counts.iloc[i,j]}/{totals.iloc[i,j]}" if totals.iloc[i,j] else "—"
            ax.text(j, i, label, ha="center", va="center", color="white" if ratio.iloc[i,j] > .57 else "#203046")
        ax.set_yticks(range(len(order)), [" · ".join(k) for k in order])
        ax.set_xticks(range(5), [f"{g[-1]}型\n(n={sizes[g]})" for g in GROUPS])
        ax.xaxis.tick_top()
        ax.set_title(f"{letter}   {title}", loc="left", weight="bold", pad=5)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, len(order)), minor=True)
        ax.grid(which="minor", color="white", linewidth=.7)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for row, (metric, title, unit, cmap) in enumerate([
        ("最大径", "c   专家记录最大径 · 中位数", "mm", "Purples"),
        ("TIL预测阳性比例", "d   TIL 预测阳性网格比例 · 中位数", "%", "YlGn"),
    ], 2):
        ax = fig.add_subplot(grid[row, 0])
        cax = fig.add_subplot(grid[row, 1])
        frame = continuous.loc[continuous.metric.eq(metric)].set_index("subtype").loc[GROUPS]
        medians = frame["median"].to_numpy() * (100 if unit == "%" else 1)
        scale_max = 10 * np.ceil(np.nanmax(medians) / 10)
        im = ax.imshow([medians], cmap=cmap, vmin=0, vmax=scale_max, aspect="auto")
        fig.colorbar(im, cax=cax, ticks=[0, scale_max]).set_label(unit, labelpad=2)
        texts = [f"{v:.1f}{unit}\n(n={n})" for v, n in zip(medians, frame.available_n)]
        for j, label in enumerate(texts):
            ax.text(j, 0, label, ha="center", va="center", color="white" if medians[j] > .64 * scale_max else "#203046")
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, loc="left", weight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.04, .004, "比例格为见到该表型的人数／该项可评估人数；— 表示无可评估记录。", fontsize=8)
    fig.get_layout_engine().set(rect=(.02, .021, .95, .975), h_pad=.11)
    save_figure(fig, "figure_subtype_phenotype_distribution")


def plot_examples(selection, audits, image_index):
    fig, axes = plt.subplots(5, 5, figsize=(7.2, 7.25),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, .52]})
    fig.subplots_adjust(left=.12, right=.99, bottom=.09, top=.92, wspace=.05, hspace=.07)
    provenance = []
    for j, (group, picked) in enumerate(selection.loc[GROUPS].iterrows()):
        patient = picked.patient_id
        region = int(picked.region)
        source = IMAGES / "inputs" / patient / "ct_views.npz"
        images = image_index.loc[(patient, str(region))]
        with np.load(source) as data:
            ct = data["ct_0"]
            mask = data["mask_0"]
            sx, sy = data["pixel_spacing_0"]
            axis, index = data["axis_index_0"]
        if axis != 2:
            raise ValueError(f"{patient} 的示例切面应为轴位")
        axes[0, j].set_title(f"{group[-1]}型", weight="bold", pad=4)
        for i in (0, 1):
            axes[i, j].imshow(ct, cmap="gray", vmin=-150, vmax=250, origin="lower", aspect=sy/sx)
        # Frozen QC flags only gate mask-driven localization; no ROI measurements are derived.
        bounds = [""] * 4
        if audits.loc[patient, "technical_review_flags"] == "未触发预设标记" and mask.any():
            y, x = np.where(mask)
            cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            radius = max(32, max(np.ptp(x) * sx, np.ptp(y) * sy) * .65)
            bounds = [cx-radius/sx, cx+radius/sx, cy-radius/sy, cy+radius/sy]
            axes[1, j].set(xlim=bounds[:2], ylim=bounds[2:])
            x0, y0 = cx-.87*radius/sx, cy-.84*radius/sy
            for color, width in [("black", 3), ("white", 1.4)]:
                axes[1, j].plot([x0, x0 + 20/sx], [y0, y0], color=color, lw=width, solid_capstyle="butt")
            axes[1, j].text(x0, y0+.08*radius/sy, "20 mm", fontsize=6, color="white",
                            bbox={"facecolor": "black", "alpha": .6, "edgecolor": "none", "pad": .4})
        else:
            axes[1, j].clear()
            axes[1, j].text(.5, .5, "局部未展示\n目标灶待确认", ha="center", va="center", transform=axes[1, j].transAxes)
        for i, scale, bar in [(2, 1024, 200), (3, 256, 50)]:
            ax = axes[i, j]
            pic = plt.imread(IMAGES / images[f"image_{scale}"])
            ax.imshow(pic, interpolation="nearest", extent=(0, scale, scale, 0))
            x0, y0 = .055*scale, .93*scale
            ax.plot([x0, x0 + bar], [y0, y0], color="white", linewidth=3, solid_capstyle="butt")
            ax.plot([x0, x0 + bar], [y0, y0], color="#111111", linewidth=1.5, solid_capstyle="butt")
            ax.text(x0, y0-.022*scale, f"{bar} µm", fontsize=6, va="bottom",
                    bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": .4})
        labels = [text for text in (picked.ct_panel_note, picked.wsi_panel_note) if text]
        note = "\n".join(labels) if labels else "形态待专业判读"
        axes[4, j].text(.5, .9, "\n".join(textwrap.fill(line, 11) for line in note.splitlines()),
                        ha="center", va="top", transform=axes[4, j].transAxes, fontsize=7)
        provenance.append((group, patient, region, index, *bounds, str(source.relative_to(RESULTS)),
                           images.image_1024, images.image_256, picked.selection_reason))
    for i, label in enumerate(["CT\n原始影像", "CT\n候选灶局部", "WSI\n低倍视野", "病理\n高倍视野", "图像判读"]):
        box = axes[i, 0].get_position()
        fig.text(.103, (box.y0 + box.y1)/2, label, ha="right", va="center", fontsize=8)
    for ax in axes.flat:
        ax.set_axis_off()
    fig.text(.12, .966, "五亚型的 CT–病理示例病例", size=11, weight="bold")
    fig.text(.12, .035, "每列为同一患者。CT 局部以现有自动掩膜定位，病理为同中心的两个尺度。\nCT 与病理仅按患者配对，尚无组织空间配准。", fontsize=7)
    pd.DataFrame(provenance, columns=["subtype", "patient_id", "region", "ct_axial_index", "crop_xmin",
                 "crop_xmax", "crop_ymin", "crop_ymax", "ct_npz", "wsi_1024um", "wsi_256um",
                 "selection_reason"]).to_csv(OUTPUT / "figure_example_sources.csv", index=False)
    save_figure(fig, "figure_subtype_ct_pathology_examples")


def main():
    OUTPUT.mkdir(exist_ok=True)
    cohort = pd.read_csv(REGIONS / "cohort_79.csv").set_index("patient_id").sort_index()
    sizes = cohort.groupby("subtype").size()
    assert sizes.loc[GROUPS].tolist() == [10, 15, 11, 16, 27]
    source = pd.read_csv(IMAGES / "source_TCIA_Radiogenomics.csv", index_col=0)
    matches = cohort.index.intersection(source.index)
    assert source.index.is_unique and len(source) == 103
    old = pd.read_csv(REGIONS / "existing_patient_expert_labels.csv").set_index("patient_id")
    prior = old.index[old[["AxisLength", *TCIA]].notna().any(axis=1)]
    expert = cohort.join(source[["AxisLength", *TCIA, "Side", "MultipleTumors"]])
    expert["TCIA_matched"] = expert.index.isin(matches)
    expert["previously_matched"] = expert.index.isin(prior)
    expert["evidence_scope"] = np.where(expert.TCIA_matched, "患者级；扫描、期相及目标灶未精确绑定", "")
    expert.to_csv(OUTPUT / "tcia_expert_patient_79.csv", encoding="utf-8-sig")
    pd.DataFrame([{"tcia_source_n": len(source), "cohort_n": len(cohort), "matched_n": len(matches),
                   "new_matches_n": len(matches.difference(prior)),
                   "previous_matches_missing_n": len(prior.difference(matches))}]).to_csv(
        OUTPUT / "tcia_match_once.csv", index=False)

    fields = pd.read_csv(REGIONS / "wsi_fields.csv", dtype={"field": str})
    assert set(fields.patient_id) == set(cohort.index) and fields.groupby(["patient_id", "field"]).size().eq(2).all()
    image_index = fields.pivot(index=["patient_id", "field"], columns="fov_um", values="image").rename(
        columns={1024: "image_1024", 256: "image_256"})
    assert len(image_index) == 237 and image_index.notna().all().all()
    blind = image_index.reset_index().rename(columns={"field": "region"})
    for col in ["image_1024", "image_256"]:
        blind[col] = "../phenotype_image_review/" + blind[col]
    for col in ["判读级别", "判读者", "组织身份", *PATHOLOGY, "备注"]:
        blind[col] = ""
    path_reviews = review_table("pathology_review_237.csv", blind, ["patient_id", "region"])

    audits = pd.read_csv(IMAGES / "technical_audit_79.csv").set_index("patient_id").loc[cohort.index]
    notes = pd.read_csv(IMAGES / "visual_observations.tsv", sep="\t").set_index("patient_id")
    visual = audits[["selected_series_uid", "phase_metadata", "technical_review_flags"]].join(
        notes[["ct_visible_note", "image_caution"]]).reset_index()
    visual["资料"] = "../phenotype_image_review/inputs/" + visual.patient_id + "/ct_views.npz"
    visual["原先有TCIA专家记录"] = np.where(visual.patient_id.isin(matches), "是", "否")
    for col in ["判读级别", "判读者", "目标灶", *CT_REVIEW, "备注"]:
        visual[col] = ""
    ct_reviews = review_table("ct_visual_review_79.csv", visual, ["patient_id"])

    rows, continuous = [], []
    for col, (field, coding) in TCIA.items():
        values = expert[col]
        if col == "Necrosis":
            values = values.where(expert.SolidComposition.eq(True))
        assert values.dropna().isin(coding).all()
        flags = pd.get_dummies(values.dropna().map(coding), dtype=bool).reindex(columns=list(coding.values()), fill_value=False)
        add_prevalence(rows, "TCIA专家影像", field, flags, cohort)
    add_continuous(continuous, "TCIA专家影像", "最大径", expert.AxisLength, cohort)

    til = pd.read_csv(RESULTS / "phenotype_til_maps" / "patient_metrics.csv").set_index("patient_id")
    assert til.index.is_unique and set(til.index) == set(cohort.index) and til.clean_fraction_threshold.eq(.5).all()
    assert til.loc[cohort.index, "subtype"].equals(cohort.subtype)
    add_continuous(continuous, "既有TIL预测", "TIL预测阳性比例", til.til_positive_fraction, cohort)

    for reviews, gate, categories in [
        (path_reviews, path_reviews["组织身份"].isin(TUMOR), PATHOLOGY),
        (ct_reviews, ct_reviews["目标灶"].eq("已确认"), CT_REVIEW),
    ]:
        is_path = reviews is path_reviews
        identity_field = "组织身份" if is_path else "目标灶"
        allowed = IDENTITIES if is_path else ["已确认", "疑似", "无法判定"]
        if not reviews[identity_field].isin(["", *allowed]).all():
            raise ValueError(f"{identity_field} 含未知填值")
        has_entry = reviews[[identity_field, *categories]].ne("").any(axis=1)
        if not (reviews.loc[has_entry, "判读级别"].isin(REVIEW_LEVELS) &
                reviews.loc[has_entry, "判读者"].str.strip().ne("")).all():
            raise ValueError("存在已填写表型的行缺少判读级别或判读者")
        patient_flags = cohort.copy()
        for level in REVIEW_LEVELS:
            source_name = ("病理" if is_path else "本地CT") + level
            eligible = reviews.loc[gate & reviews["判读级别"].eq(level)]
            patient_flags[f"{level}::可判读{'区域' if is_path else '目标灶'}数"] = (
                eligible.groupby("patient_id").size().reindex(cohort.index, fill_value=0)
            )
            for field, labels in categories.items():
                flags = patient_presence(eligible, field, labels, multiple=is_path and field == "组织结构")
                add_prevalence(rows, source_name, field, flags, cohort)
                patient_flags = patient_flags.join(flags.add_prefix(f"{level}::{field}::"))
        patient_flags.to_csv(OUTPUT / ("pathology_patient_79.csv" if is_path else "ct_visual_patient_79.csv"),
                             encoding="utf-8-sig")

    prevalence = pd.DataFrame(rows, columns=["source", "field", "category", "subtype", "positive_n",
                                             "available_n", "subtype_n", "proportion"])
    continuous = pd.DataFrame(continuous, columns=["source", "metric", "subtype", "available_n",
                                                   "subtype_n", "median", "q1", "q3"])
    prevalence.to_csv(OUTPUT / "subtype_phenotype_prevalence.csv", index=False, encoding="utf-8-sig")
    continuous.to_csv(OUTPUT / "subtype_phenotype_continuous.csv", index=False, encoding="utf-8-sig")

    eligible = expert.loc[audits.technical_review_flags.eq("未触发预设标记")].reset_index()
    examples = eligible.sort_values(["TCIA_matched", "patient_id"], ascending=[False, True]).drop_duplicates("subtype")
    flagged = pd.read_csv(REGIONS / "flagged_regions_with_model_evidence.csv", dtype={"field": str})
    flagged_index = pd.MultiIndex.from_frame(flagged[["patient_id", "field"]])
    first_available = image_index.loc[~image_index.index.isin(flagged_index)].reset_index().groupby("patient_id").field.min()
    examples = examples[["subtype", "patient_id"]].sort_values("subtype").assign(
        region=examples.patient_id.map(first_available), ct_panel_note="", wsi_panel_note="",
        selection_reason="示例。优先现有CT无预设技术标记且有TCIA记录，再按患者ID和无既有疑点的区域号排序")
    selection = review_table("figure_example_selection.csv", examples, ["subtype"]).set_index("subtype")
    for group, row in selection.iterrows():
        if cohort.loc[row.patient_id, "subtype"] != group or (row.patient_id, row.region) not in image_index.index:
            raise ValueError(f"{group} 的示例患者或区域无效")
    font = IMAGES / "fonts" / "DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 8,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    plot_heatmap(prevalence, continuous, sizes)
    plot_examples(selection, audits, image_index)
    print(f"TCIA匹配 {len(matches)}/{len(cohort)}，新增 {len(matches.difference(prior))}；图表保存在 {OUTPUT.name}/")


if __name__ == "__main__":
    main()
