"""Build the Chapter 4 patient and subtype phenotype tables without drawing figures."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal


BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent
REGIONS = RESULTS / "phenotype_region_validation"
IMAGES = RESULTS / "phenotype_image_review"
FORMAL = RESULTS.parent / "output_kirc" / "final_subtype_analysis"
TIL = RESULTS / "phenotype_til_maps"

CT_EXPERT = {
    "boundary": {True: "清晰", False: "不清晰"},
    "composition": {True: "实性", False: "囊性"},
    "growth": {"Entirely Endophytic": "完全内生", "<50% exophytic": "外生不足50%", ">= 50% exophytic": "外生至少50%"},
    "necrosis_solid": {"0% (no necrosis)": "0%", "1-33% present": "1–33%", "34-66% present": "34–66%", "67-100% present": "67–100%"},
}
CT_RAD = {
    "original_shape_Sphericity": "球形度",
    "original_firstorder_Range": "灰度极差",
    "original_glcm_JointEntropy": "GLCM联合熵",
    "original_glcm_MaximumProbability": "GLCM最大概率",
    "original_ngtdm_Complexity": "NGTDM复杂度",
    "original_glszm_HighGrayLevelZoneEmphasis": "GLSZM高灰度区域强调",
}
PATH_FIELDS = {
    "组织结构": ["巢状", "腺泡状", "管状", "实性片状", "乳头样", "其他"],
    "细胞形态": ["透明胞质", "嗜酸性胞质", "混合型", "其他"],
    "血管结构": ["丰富细密网络", "稀疏网络", "散在血管"],
    "核大小": ["小", "中", "大"],
    "核异型性": ["轻", "中", "明显"],
    "核仁显著程度": ["不显著", "高倍显著", "低倍可辨"],
    "间质丰富度": ["少", "中", "多"],
    "纤维化": ["见到", "未见"],
    "淋巴细胞浸润": ["少", "中", "多"],
    "局部免疫细胞聚集": ["见到", "未见"],
    "坏死": ["见到", "未见"],
}
TIL_FIELDS = ["til_positive_fraction", "moran_i", "mean_probability"]
TRIAGE = {
    ("TCGA-B0-5698", 1): "中心簇状结构外有清晰环形间隙，低倍见多个相似轮廓和管样结构。",
    ("TCGA-BP-4971", 3): "中心团状结构被环形间隙包绕，低倍见多个相似结构，周围多小管样轮廓。",
    ("TCGA-BP-4989", 2): "低倍多见圆形簇状结构伴周围间隙，高倍可见周围多处小管样管腔。",
    ("TCGA-BP-4994", 1): "低倍可见多个团簇样轮廓及密集小管样结构，高倍见团簇及周边间隙。",
}


def write(table, name):
    table.to_csv(BASE / f"{name}.csv", index=False, encoding="utf-8-sig")


def summarize(cohort, values, source, field, categories=None, unit="", eligible=None):
    data = cohort.join(values.rename("value"))
    data["eligible"] = True if eligible is None else eligible
    rows = []
    for subtype, group in data.groupby("subtype"):
        observed = group.loc[group.eligible, "value"].dropna()
        counts = dict(source=source, feature=field, unit=unit, subtype=subtype, subtype_n=len(group),
                      eligible_n=int(group.eligible.sum()), available_n=len(observed),
                      missing_among_eligible_n=int(group.eligible.sum()) - len(observed))
        if categories is None:
            q1, median, q3 = observed.quantile([.25, .50, .75]) if len(observed) else [np.nan] * 3
            rows.append(dict(counts, statistic="continuous", median=median, q1=q1, q3=q3, iqr=q3-q1))
        else:
            for category in categories:
                n = int(observed.eq(category).sum())
                rows.append(dict(counts, statistic="categorical", category=category,
                                 positive_n=n if len(observed) else np.nan,
                                 proportion=n / len(observed) if len(observed) else np.nan))
    return rows


def expert_test(subtype, values, rng):
    tested = pd.DataFrame({"subtype": subtype, "value": values}).dropna()
    if tested.value.nunique() < 2 or tested.subtype.nunique() < 2:
        return np.nan, "insufficient_variation"
    if pd.api.types.is_numeric_dtype(tested.value):
        return kruskal(*(g.value for _, g in tested.groupby("subtype"))).pvalue, "Kruskal–Wallis"
    groups, labels = pd.factorize(tested.subtype)
    categories, names = pd.factorize(tested.value)
    n_columns = len(names)
    shape = (len(labels), n_columns)
    expected = np.outer(np.bincount(groups), np.bincount(categories)) / len(tested)

    def chi(labels):
        cells = np.bincount(groups*n_columns + labels, minlength=np.prod(shape)).reshape(shape)
        return ((cells - expected)**2 / expected).sum()

    observed = chi(categories)
    exceeds = sum(chi(rng.permutation(categories)) >= observed - 1e-12 for _ in range(9999))
    return (exceeds + 1) / 10000, "permutation_chi_square_9999"


def analyze_ct(cohort):
    expert = pd.read_csv(IMAGES / "source_TCIA_Radiogenomics.csv", index_col=0)
    ct = cohort.join(expert[["AxisLength", "WellDefinedMargin", "SolidComposition", "GrowthPattern",
                             "Necrosis", "Side", "MultipleTumors"]])
    ct["tcia_record_available"] = ct.index.isin(expert.index)
    ct["tcia_scan_lesion_link"] = np.where(ct.tcia_record_available, "患者级；未绑定当前CT/期相/病灶", "")
    ct.rename(columns={"AxisLength": "max_diameter_mm"}, inplace=True)
    is_solid = ct.SolidComposition.eq(True)
    for name, field in zip(CT_EXPERT, ["WellDefinedMargin", "SolidComposition", "GrowthPattern", "Necrosis"]):
        raw = ct[field].where(is_solid) if field == "Necrosis" else ct[field]
        if not raw.dropna().isin(CT_EXPERT[name]).all():
            raise ValueError(f"Unexpected TCIA category in {field}")
        ct[name] = raw.map(CT_EXPERT[name])

    audit = pd.read_csv(IMAGES / "technical_audit_79.csv").set_index("patient_id")
    ct = ct.join(audit[["selected_series_uid", "phase_metadata", "technical_review_flags"]])
    clean = (audit.technical_review_flags.eq("未触发预设标记") & audit.ct_mask_geometry_match &
             audit.cache_voxel_count_match)
    ct["autoseg_mask_volume_ml"] = audit.volume_ml.where(clean)
    review = pd.read_csv(BASE / "ct_visual_review_79.csv").set_index("patient_id")
    ct = ct.join(review[["ct_visible_note", "判读级别", "判读者", "目标灶"]])
    ct_expert_read = review["判读级别"].eq("专业判读") & review["目标灶"].eq("已确认") & review["判读者"].notna()
    for name, column in {"shape": "形态", "attenuation_uniformity": "灰度均匀程度",
                         "low_attenuation_area": "低密度区"}.items():
        ct[name] = review[column].where(ct_expert_read)
    for field in ["verified_tumor_volume_ml", "enhancement_degree", "enhancement_uniformity",
                  "cystic_change", "mixed_solid_cystic"]:
        ct[field] = np.nan
    rad = pd.read_csv(FORMAL / "ct_patient_features.csv").set_index("case_id")
    ct = ct.join(rad[list(CT_RAD)])
    write(ct.reset_index(), "ct_patient_phenotypes")

    rows, tests = [], []
    rng = np.random.default_rng(42)
    for field in ["max_diameter_mm", *CT_EXPERT]:
        valid = ct["tcia_record_available"] if field != "necrosis_solid" else ct["composition"].eq("实性")
        categories = list(CT_EXPERT[field].values()) if field in CT_EXPERT else None
        rows += summarize(cohort, ct[field], "TCIA_patient_expert", field, categories,
                          unit="mm" if field == "max_diameter_mm" else "", eligible=valid)
        p, test = expert_test(cohort.subtype, ct[field], rng)
        tests.append((field, p, test))
    tests = pd.DataFrame(tests, columns=["feature", "expert_p", "expert_test"])
    eligible_tests = tests.expert_p.notna()
    tests.loc[eligible_tests, "expert_q_bh"] = false_discovery_control(tests.loc[eligible_tests, "expert_p"])
    for field, cats in {
        "shape": ["类圆形", "规则", "不规则", "分叶"],
        "attenuation_uniformity": ["相对均匀", "不均匀"],
        "low_attenuation_area": ["见到", "未见"],
        "enhancement_degree": ["轻度", "中度", "明显"],
        "enhancement_uniformity": ["均匀", "不均匀"],
        "cystic_change": ["见到", "未见"],
        "mixed_solid_cystic": ["见到", "未见"],
    }.items():
        rows += summarize(cohort, ct[field], "local_CT_specialist", field, cats)
    rows += summarize(cohort, ct.verified_tumor_volume_ml, "local_CT_specialist", "verified_tumor_volume_ml", unit="mL")
    rows += summarize(cohort, ct.autoseg_mask_volume_ml, "autoseg_without_existing_QC_flags",
                      "autoseg_mask_volume_ml", unit="mL", eligible=clean)
    for feature in CT_RAD:
        rows += summarize(cohort, ct[feature], "existing_radiomics", feature, unit="standardized")
    summary = pd.DataFrame(rows).merge(tests, on="feature", how="left")
    contrast = pd.read_csv(FORMAL / "ct_subtype_vs_core_rest.csv")
    contrast["subtype"] = "Subtype " + contrast.subtype_id.str[-2:].astype(int).map(dict(enumerate("ABCDE", 1)))
    summary = summary.merge(contrast[["subtype", "feature", "cliffs_delta", "q_value"]],
                            on=["subtype", "feature"], how="left").rename(columns={"q_value": "radiomics_q_existing"})
    write(summary, "ct_subtype_summary")


def analyze_pathology(cohort):
    filename = BASE / "pathology_region_review.csv"
    earlier = pd.read_csv(BASE / "pathology_review_237.csv")
    if filename.exists():
        current = pd.read_csv(filename)
        editable = current[["patient_id", "region", "判读级别", "判读者", "组织身份", *PATH_FIELDS, "坏死分布备注", "备注"]]
    else:
        editable = earlier.reindex(columns=["patient_id", "region", "判读级别", "判读者", "组织身份",
                                            *PATH_FIELDS, "坏死分布备注", "备注"])
    assert set(map(tuple, editable[["patient_id", "region"]].to_numpy())) == set(
        map(tuple, earlier[["patient_id", "region"]].to_numpy()))
    review = earlier[["patient_id", "region", "image_256", "image_1024"]].merge(
        editable, on=["patient_id", "region"], validate="one_to_one")
    prior = pd.read_csv(REGIONS / "flagged_regions_with_model_evidence.csv")
    prior = prior[["patient_id", "field", "tumor_probability", "visual_flag"]].rename(columns={"field": "region"})
    prior["双尺度复看所见"] = [TRIAGE[(row.patient_id, row.region)] for row in prior.itertuples()]
    review = review.merge(prior, on=["patient_id", "region"], how="left", validate="one_to_one")
    review["priority_review"] = review.visual_flag.notna()
    specialist = review["判读级别"].eq("专业判读") & review["判读者"].fillna("").str.strip().ne("")
    identities = ["肿瘤", "混合且肿瘤可辨", "疑似正常组织", "正常肾组织", "非肿瘤", "坏死区",
                  "炎症或免疫聚集区", "混合且肿瘤不可辨", "无法判定"]
    if not review["组织身份"].dropna().isin(identities).all():
        raise ValueError("组织身份含未定义值")
    identified = specialist & review["组织身份"].isin(
        ["肿瘤", "混合且肿瘤可辨", "正常肾组织", "非肿瘤", "坏死区", "炎症或免疫聚集区"])
    tumor = specialist & review["组织身份"].isin(["肿瘤", "混合且肿瘤可辨"])
    review["identity_status"] = np.select([identified, specialist, review.priority_review],
        ["专业判读已有记录", "专业判读未能确认", "疑似非肿瘤肾实质，待专业复核"], default="待专业判读")
    write(review, "pathology_region_review")

    region = review.loc[tumor, ["patient_id", "region", "image_256", "image_1024", "判读者", "组织身份",
                               *PATH_FIELDS, "坏死分布备注", "备注"]].join(cohort, on="patient_id")
    write(region, "pathology_region_phenotypes")
    path = cohort.copy()
    for name, selection in [("indexed_regions", review), ("priority_regions", review.loc[review.priority_review]),
                            ("identified_regions", review.loc[identified]), ("confirmed_tumor_regions", region)]:
        path[name] = selection.groupby("patient_id").size().reindex(path.index, fill_value=0)

    rows = []
    for field, categories in PATH_FIELDS.items():
        values = region.set_index("patient_id")[field].replace("无法评估", np.nan).dropna()
        if field != "组织结构" and not values.isin(categories).all():
            raise ValueError(f"{field} 需填写一个已定义类别")
        # Any regional observation counts once per patient. A checked negative requires
        # no positive anywhere among the assessed regions for that patient.
        by_patient = values.map(lambda v: [x.strip() for x in v.split("|")]).groupby(level=0).sum().map(set)
        if field == "组织结构" and not all(codes.issubset(categories) for codes in by_patient):
            raise ValueError(f"{field} 含未定义类别")
        if categories == ["见到", "未见"]:
            by_patient = by_patient.map(lambda seen: {"见到"} if "见到" in seen else {"未见"})
        path[f"{field}__可评估区域数"] = values.groupby(level=0).size().reindex(path.index, fill_value=0)
        path[f"{field}__患者观察集合"] = by_patient.map(lambda seen: "|".join(c for c in categories if c in seen))
        for label in categories:
            counted = by_patient.map(lambda seen: label if label in seen else "未观察到该类别")
            rows += summarize(cohort, counted, "confirmed_regional_pathology", field, [label])
    # Regional coexistence is only a descriptive measure among patients with >=2 assessed fields.
    for field in ("组织结构", "细胞形态", "血管结构"):
        eligible = path[f"{field}__可评估区域数"].ge(2)
        regional = (region.loc[region[field].ne("无法评估")].dropna(subset=[field])
                    .groupby("patient_id")[field].agg(lambda v: len({frozenset(x.strip() for x in s.split("|")) for s in v})))
        status = regional.gt(1).map({True: "区域记录有差异", False: "区域记录一致"}).where(eligible)
        path[f"{field}__跨区域差异"] = status
        rows += summarize(cohort, status, "confirmed_regional_pathology", field + "跨区域记录",
                          ["区域记录有差异", "区域记录一致"], eligible=eligible)

    report = pd.read_csv(FORMAL / "pathreport_case_core_fields.csv").set_index("case_id")
    path = path.join(report[["histology_normalized", "fuhrman_grade_normalized", "tumor_size_cm_normalized",
                             "t_stage_normalized", "source_match_key"]])
    report_present = path.source_match_key.notna()
    grade = path.fuhrman_grade_normalized
    rows += summarize(cohort, grade.eq("4").map({True: "G4", False: "其余历史分级"}).where(grade.notna()),
                      "historical_resection_report", "Fuhrman_grade_4", ["G4", "其余历史分级"], eligible=report_present)
    present_histology = path.histology_normalized
    rows += summarize(cohort, present_histology, "historical_resection_report", "reported_histology",
                      list(present_histology.dropna().unique()), eligible=report_present)
    rows += summarize(cohort, path.tumor_size_cm_normalized, "historical_resection_report",
                      "reported_tumor_diameter", unit="cm", eligible=report_present)

    til = pd.read_csv(TIL / "patient_metrics.csv").set_index("patient_id")
    assert til.loc[cohort.index, "subtype"].equals(cohort.subtype) and til.clean_fraction_threshold.eq(.5).all()
    path = path.join(til[TIL_FIELDS])
    for field in TIL_FIELDS:
        rows += summarize(cohort, path[field], "existing_TIL_map", field,
                          unit="index" if field == "moran_i" else "fraction")
    summary = pd.DataFrame(rows)
    for feature, series in [("priority_regions", path.priority_regions), ("identified_regions", path.identified_regions),
                            ("patients_with_confirmed_tumor_region", path.confirmed_tumor_regions.gt(0).astype(int))]:
        summary = pd.concat([summary, path.assign(value=series).groupby("subtype").value.sum().rename("count").reset_index()
                            .assign(source="review_progress", feature=feature, statistic="coverage")],
                            ignore_index=True)
    tests = pd.read_csv(TIL / "omnibus_tests.csv").rename(columns={"metric": "feature", "q_bh": "TIL_global_q_existing"})
    write(path.reset_index(), "pathology_patient_phenotypes")
    write(summary.merge(tests[["feature", "TIL_global_q_existing"]], on="feature", how="left"),
          "pathology_subtype_summary")


if __name__ == "__main__":
    cohort = pd.read_csv(REGIONS / "cohort_79.csv").set_index("patient_id").sort_index()
    assert cohort.groupby("subtype").size().tolist() == [10, 15, 11, 16, 27]
    analyze_ct(cohort)
    analyze_pathology(cohort)
