"""
Sinh toàn bộ 8 hình/sơ đồ chất lượng bài báo khoa học (300 DPI) cho báo cáo LaTeX
dự án Fake Job Posting Detection (nhánh FT-Cluster + FastText + Blend).
  - Hình 1..5: Quan sát tiền đề (EDA Motivation -> Quyết định tiền xử lý) từ train.csv.
  - Hình 6..8: Đối chứng tiền xử lý (Ablation), So sánh mô hình (2 bộ CV), và Đánh giá Hold-out Test.
"""

import html
import json
import re
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BASE = Path("Project_Fake_Job_Prediction")
FIG_DIR = BASE / "report" / "figures_ft"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
BLUE = "#2E6EA6"
TEAL = "#1F8A70"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s)
    s = re.sub(r'''(?:href|src)\s*=\s*["'](#(?:URL|EMAIL|PHONE)_[a-f0-9]+#)["']''', r" \1 ", s, flags=re.I)
    for tag in ["URL", "EMAIL", "PHONE"]:
        s = re.sub(fr"#{tag}_[a-f0-9]+#", f" MASK{tag} ", s, flags=re.I)
    s = re.sub(r"(?s)<!--.*?-->", " ", s)
    s = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", s)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


# Load train.csv & test.csv (raw EMSCAD)
train_raw = pd.read_csv(BASE / "train.csv")
test_raw = pd.read_csv(BASE / "test.csv")
y_raw = train_raw["fraudulent"].map({"t": 1, "f": 0}).astype(int)

# Deduplicated train (for clean EDA stats after dropping in_balanced_dataset)
tr = train_raw.drop(columns=["in_balanced_dataset"]).copy()
for c in ["telecommuting", "has_company_logo", "has_questions", "fraudulent"]:
    tr[c] = tr[c].map({"t": 1, "f": 0}).astype("int8")
tr = tr.drop_duplicates(ignore_index=True)
y_tr = tr["fraudulent"].values

# Load real benchmark metrics & arrays
metrics = json.loads((BASE / "report" / "ft_cluster_report_metrics.json").read_text(encoding="utf-8"))
arrs = np.load(BASE / "report" / "ft_cluster_eval_arrays.npz")


# ==============================================================================
# HÌNH 1: Mất cân bằng nhãn (~20:1) & Tỷ lệ thiếu khác biệt giữa Tin thật vs Tin giả
# Motivation -> Không xóa dòng thiếu, tạo cờ thiếu, dùng AP/F1 thay Accuracy
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1, 1.55]})

counts = [(y_tr == 0).sum(), (y_tr == 1).sum()]
bars = ax1.bar(["Tin thật (0)", "Tin giả (1)"], counts, color=[BLUE, CRIMSON], width=0.52, edgecolor="white")
for b, cnt in zip(bars, counts):
    pct = 100 * cnt / len(y_tr)
    ax1.text(b.get_x() + b.get_width() / 2, cnt + 260, f"{cnt:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, max(counts) * 1.18)
ax1.set_ylabel("Số lượng tin (tập Train sạch)")
ax1.set_title("(a) Mất cân bằng lớp nghiêm trọng (~20 : 1)", fontweight="bold", pad=10)
ax1.annotate(
    "Đoán toàn bộ là thật vẫn đạt\nAccuracy = 95,14% nhưng Recall = 0%\n→ Chọn AP (PR-AUC) & F1 lớp 1",
    xy=(1, counts[1] + 1950), xytext=(0.30, 8200),
    fontsize=8.3, bbox=dict(boxstyle="round,pad=0.4", fc="#FFF7ED", ec=AMBER, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
)

miss_cols = [
    ("salary_range", "Khoảng lương"),
    ("department", "Phòng ban"),
    ("required_education", "Học vấn"),
    ("benefits", "Quyền lợi"),
    ("required_experience", "Kinh nghiệm"),
    ("industry", "Ngành nghề"),
    ("function", "Chức năng"),
    ("company_profile", "Hồ sơ công ty"),
    ("requirements", "Yêu cầu"),
]
real_m, fake_m, lbls = [], [], []
for col, vn in miss_cols:
    is_miss = tr[col].isna() | tr[col].astype(str).str.strip().eq("")
    real_m.append(100 * is_miss[y_tr == 0].mean())
    fake_m.append(100 * is_miss[y_tr == 1].mean())
    lbls.append(vn)

y_pos = np.arange(len(lbls))
h = 0.36
ax2.barh(y_pos + h / 2, real_m, h, label="Tin thật (0)", color=BLUE, alpha=0.88)
ax2.barh(y_pos - h / 2, fake_m, h, label="Tin giả (1)", color=CRIMSON, alpha=0.90)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(lbls, fontsize=9)
ax2.invert_yaxis()
ax2.set_xlim(0, 102)
ax2.set_xlabel("Tỷ lệ thiếu dữ liệu (%)")
ax2.set_title("(b) Chênh lệch tỷ lệ thiếu giữa Tin thật và Tin giả", fontweight="bold", pad=10)
ax2.legend(loc="lower right", frameon=True)
# Highlight company_profile jump
idx_cp = [c for c, _ in miss_cols].index("company_profile")
ax2.annotate(
    f"Hồ sơ công ty:\nGiả thiếu {fake_m[idx_cp]:.1f}% vs Thật {real_m[idx_cp]:.1f}%\n→ Giữ dòng thiếu & tạo cờ missing",
    xy=(fake_m[idx_cp], idx_cp - h / 2), xytext=(48, idx_cp - 1.3),
    fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=CRIMSON, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_imbalance_missing.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 2: Rò rỉ nhãn (in_balanced_dataset) & Hiện tượng trùng lặp văn mẫu
# Motivation -> Loại in_balanced_dataset, chỉ dedup train, dùng 2 bộ Group CV
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))

ibd = train_raw["in_balanced_dataset"]
rates_ibd = [
    100 * y_raw[ibd == "f"].mean(),
    100 * y_raw[ibd == "t"].mean(),
]
n_ibd = [(ibd == "f").sum(), (ibd == "t").sum()]
b1 = ax1.bar(
    [f"in_balanced = 'f'\n(n = {n_ibd[0]:,})", f"in_balanced = 't'\n(n = {n_ibd[1]:,})"],
    rates_ibd, color=[SLATE, CRIMSON], width=0.48,
)
for b, r in zip(b1, rates_ibd):
    ax1.text(b.get_x() + b.get_width() / 2, r + 1.3, f"{r:.2f}%", ha="center", fontweight="bold", fontsize=10)
ax1.set_ylim(0, 62)
ax1.set_ylabel("Tỷ lệ tin lừa đảo (%)")
ax1.set_title("(a) Bẫy rò rỉ nhãn ở cột in_balanced_dataset", fontweight="bold", pad=10)
ax1.annotate(
    "Chênh gấp ~20 lần do quy trình\nlấy mẫu cân bằng dùng nhãn thật\n→ Bắt buộc LOẠI BỎ trước khi tạo X",
    xy=(1, rates_ibd[1] - 4), xytext=(0.02, 33),
    fontsize=8.3, bbox=dict(boxstyle="round,pad=0.4", fc="#FEF2F2", ec=CRIMSON, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
)

# Overlap / repetition stats on train & train-test
desc_tr = tr["description"].map(clean_text).str.casefold()
prof_tr = tr["company_profile"].map(clean_text).str.casefold()
desc_te = test_raw["description"].map(clean_text).str.casefold()
prof_te = test_raw["company_profile"].map(clean_text).str.casefold()

nonempty_prof_tr = prof_tr[prof_tr != ""]
vc_prof = nonempty_prof_tr.value_counts()
pct_prof_repeated = 100 * nonempty_prof_tr.isin(vc_prof[vc_prof > 1].index).mean()
vc_desc = desc_tr[desc_tr != ""].value_counts()
pct_desc_repeated = 100 * desc_tr.isin(vc_desc[vc_desc > 1].index).mean()
pct_te_desc_in_tr = 100 * desc_te.isin(set(desc_tr) - {""}).mean()
pct_te_prof_in_tr = 100 * prof_te[prof_te != ""].isin(set(nonempty_prof_tr)).mean()

dup_labels = [
    "Tin có hồ sơ lặp\ntrong tập Train",
    "Tin có mô tả lặp\ntrong tập Train",
    "Tin Test có hồ sơ\nđã gặp ở Train",
    "Tin Test có mô tả\nđã gặp ở Train",
]
dup_vals = [pct_prof_repeated, pct_desc_repeated, pct_te_prof_in_tr, pct_te_desc_in_tr]
b2 = ax2.barh(dup_labels, dup_vals, color=[NAVY, BLUE, AMBER, CRIMSON], height=0.55)
for b, v in zip(b2, dup_vals):
    ax2.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9.5)
ax2.invert_yaxis()
ax2.set_xlim(0, 108)
ax2.set_xlabel("Tỷ lệ bản ghi (%)")
ax2.set_title("(b) Mức độ lặp mẫu mô tả & hồ sơ công ty", fontweight="bold", pad=10)
ax2.annotate(
    "Chia ngẫu nhiên gây rò rỉ văn mẫu\n→ Dùng 2 bộ StratifiedGroupKFold:\nGroup-Desc & Group-Desc+Profile",
    xy=(pct_desc_repeated, 1), xytext=(38, 2.3),
    fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=BLUE, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_leakage_duplicates.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 3: Quan sát các cột khó (location 5 cờ, salary_range, đuôi dài department/industry)
# Motivation -> has_salary, Top 10 country + 5 cờ, FT-Cluster + FastText fallback
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

# Panel (a): 5 location format flags vs baseline fraud rate
loc = tr["location"].fillna("")
parts = loc.str.split(",").map(lambda xs: [x.strip() for x in xs])
country = parts.str[0].str.upper()
state = parts.str[1].fillna("").str.upper()
city = parts.map(lambda xs: ", ".join(filter(None, xs[2:])))
loc_flags = {
    "Mức nền tập Train": np.ones(len(tr), dtype=bool),
    "Thiếu thành phố\n(loc_city_missing)": (country != "") & (city == ""),
    "Hơn 3 phần dấu phẩy\n(loc_is_multi_part)": parts.str.len() > 3,
    "Dư khoảng trắng cuối\n(loc_trail_city)": (city != "") & (loc != loc.str.rstrip()),
    "Thành phố IN HOA\n(loc_is_city_upper)": (city.str.len() > 2) & city.str.isupper(),
}
lf_names = list(loc_flags.keys())
lf_rates = [100 * y_tr[m].mean() for m in loc_flags.values()]
lf_colors = [SLATE, BLUE, BLUE, AMBER, CRIMSON]
b_lf = axes[0].barh(lf_names, lf_rates, color=lf_colors, height=0.58)
for b, r in zip(b_lf, lf_rates):
    axes[0].text(r + 0.8, b.get_y() + b.get_height() / 2, f"{r:.1f}%", va="center", fontsize=8.5, fontweight="bold")
axes[0].invert_yaxis()
axes[0].set_xlim(0, max(lf_rates) * 1.25)
axes[0].set_xlabel("Tỷ lệ tin giả (%)")
axes[0].set_title("(a) Tín hiệu từ lỗi định dạng location", fontweight="bold", fontsize=9.8, pad=8)

# Panel (b): salary_range breakdown
sr = tr["salary_range"].fillna("").astype(str).str.strip()
s_empty = sr.eq("")
s_zero = sr.str.match(r"^0-\d+$")
s_valid = (~s_empty) & (~s_zero)
sal_lbls = [
    f"Để trống\n(n={s_empty.sum():,})",
    f"Có mức lương >0\n(n={s_valid.sum():,})",
    f"Bắt đầu bằng 0\n(n={s_zero.sum():,})",
]
sal_rates = [100 * y_tr[s_empty].mean(), 100 * y_tr[s_valid].mean(), 100 * y_tr[s_zero].mean()]
b_sr = axes[1].bar(sal_lbls, sal_rates, color=[SLATE, BLUE, AMBER], width=0.52)
for b, r in zip(b_sr, sal_rates):
    axes[1].text(b.get_x() + b.get_width() / 2, r + 0.4, f"{r:.2f}%", ha="center", fontsize=9, fontweight="bold")
axes[1].set_ylim(0, max(sal_rates) * 1.38)
axes[1].set_ylabel("Tỷ lệ tin giả (%)")
axes[1].set_title("(b) Cột salary_range (thiếu 84%, không đơn vị)", fontweight="bold", fontsize=9.8, pad=8)
axes[1].annotate(
    "Thiếu đơn vị tiền tệ & kỳ trả\n→ Chỉ giữ cờ has_salary",
    xy=(1, sal_rates[1]), xytext=(0.15, max(sal_rates) * 1.12),
    fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=AMBER, lw=0.9),
)

# Panel (c): Long-tail coverage of department & industry
dep_norm = tr["department"].dropna().astype(str).str.strip().str.casefold().replace(r"\s+", " ", regex=True)
dep_norm = dep_norm[dep_norm != ""]
ind_norm = tr["industry"].dropna().astype(str).str.strip().str.casefold().replace(r"\s+", " ", regex=True)
ind_norm = ind_norm[ind_norm != ""]

vc_dep = dep_norm.value_counts()
vc_ind = ind_norm.value_counts()
thresholds = [1, 5, 10, 20, 50]
cov_dep = [100 * vc_dep[vc_dep >= t].sum() / len(dep_norm) for t in thresholds]
cov_ind = [100 * vc_ind[vc_ind >= t].sum() / len(ind_norm) for t in thresholds]

axes[2].plot(thresholds, cov_ind, "o-", color=NAVY, lw=2.2, label=f"industry ({len(vc_ind)} nhãn)")
axes[2].plot(thresholds, cov_dep, "s-", color=CRIMSON, lw=2.2, label=f"department ({len(vc_dep):,} nhãn)")
axes[2].axvline(20, ls="--", color=SLATE, lw=1.1)
axes[2].annotate(
    f"Tại >=20: department\nmất {100-cov_dep[3]:.1f}% vào OTHER\n→ Phân cụm + FastText",
    xy=(20, cov_dep[3]), xytext=(23, 62),
    fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=0.9),
    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1),
)
axes[2].set_xlabel("Ngưỡng số tin tối thiểu giữ riêng (OHE)")
axes[2].set_ylabel("Độ phủ mẫu có giá trị (%)")
axes[2].set_ylim(35, 105)
axes[2].set_title("(c) Đuôi dài department & industry", fontweight="bold", fontsize=9.8, pad=8)
axes[2].legend(loc="lower left", fontsize=8.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_hard_columns_eda.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 4: 6 Heatmap 2x2 hiệu ứng tương tác đa cột (n >= 200, P(fraud|X) >= 18%)
# Motivation -> 12 cờ tương tác int_* và 9 đặc trưng HTML/cách viết
# ==============================================================================
raw_req = tr["requirements"].fillna("")
clean_req = raw_req.map(clean_text)
clean_prof = tr["company_profile"].fillna("").map(clean_text)
clean_desc = tr["description"].fillna("").map(clean_text)
words_req = clean_req.str.split().str.len()

no_logo = tr["has_company_logo"].eq(0)
no_q = tr["has_questions"].eq(0)
prof_miss = clean_prof.eq("")
no_li = (words_req > 0) & ~raw_req.str.contains(r"(?i)<li\b")
money = clean_desc.str.contains(r"(?i)(?:[$£€]\s*\d|\d[\d,.]*\s*(?:usd|dollars?))")
raw_all = tr[["title", "company_profile", "description", "requirements", "benefits"]].fillna("")
no_url = raw_all.replace(r"(?i)#url_[a-f0-9]+#", " ", regex=True)
has_email = no_url.apply(lambda s: s.str.contains(r"(?i)#email_[a-f0-9]+#")).any(axis=1)
is_admin = tr["function"].fillna("").str.strip().str.casefold().eq("administrative")
is_ustx = country.eq("US") & state.eq("TX")

pairs_hm = [
    ("Logo công ty", ["Có logo", "Không logo"], no_logo, "Hồ sơ công ty", ["Có hồ sơ", "Thiếu hồ sơ"], prof_miss),
    ("Logo công ty", ["Có logo", "Không logo"], no_logo, "Thẻ <li> ở Requirements", ["Có <li>", "Không <li>"], no_li),
    ("Logo công ty", ["Có logo", "Không logo"], no_logo, "Nhắc tiền ở Description", ["Không", "Có tiền"], money),
    ("Logo công ty", ["Có logo", "Không logo"], no_logo, "Mã #EMAIL_ trong tin", ["Không", "Có email"], has_email),
    ("Câu hỏi sàng lọc", ["Có câu hỏi", "Không câu hỏi"], no_q, "Chức năng Administrative", ["Khác", "Admin"], is_admin),
    ("Bang US_TX", ["Khác", "US_TX"], is_ustx, "Thẻ <li> ở Requirements", ["Có <li>", "Không <li>"], no_li),
]

fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8))
for ax, (r_title, r_lbls, r_cond, c_title, c_lbls, c_cond) in zip(axes.ravel(), pairs_hm):
    mat = np.zeros((2, 2))
    cnts = np.zeros((2, 2), dtype=int)
    for i, rv in enumerate([False, True]):
        for j, cv in enumerate([False, True]):
            m = (r_cond == rv) & (c_cond == cv)
            cnts[i, j] = int(m.sum())
            mat[i, j] = 100 * y_tr[m].mean() if m.sum() > 0 else 0.0
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=45, aspect="auto")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            txt_c = "white" if mat[i, j] >= 24 else "#111827"
            ax.text(j, i, f"{mat[i, j]:.1f}%\n(n={cnts[i, j]:,})", ha="center", va="center", color=txt_c, fontsize=9, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(c_lbls, fontsize=8.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(r_lbls, fontsize=8.5)
    ax.set_xlabel(c_title, fontsize=8.8, fontweight="bold")
    ax.set_ylabel(r_title, fontsize=8.8, fontweight="bold")

fig.suptitle("Hiệu ứng tương tác đa cột (Synergy) trên tập Train — động lực tạo 12 cờ int_* & cờ HTML", fontsize=11.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(FIG_DIR / "fig4_synergy_heatmaps.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 5: Sơ đồ kiến trúc Pipeline FT-Cluster (0 leakage nội bộ từng fold)
# ==============================================================================
fig, ax = plt.subplots(figsize=(13.0, 5.4))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.4)
ax.axis("off")

def draw_box(x, y, w, h, title, body, fc, ec, title_c="white", body_c="#111827"):
    # Header bar + body box
    box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", fc=fc, ec=ec, lw=1.4)
    ax.add_patch(box)
    hdr_h = 0.42
    hdr = mpatches.FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.06,rounding_size=0.10", fc=ec, ec=ec, lw=1.0)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center", color=title_c, fontsize=8.8, fontweight="bold")
    ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center", color=body_c, fontsize=7.9, linespacing=1.35)

# Outer dashed frame for fold-internal fit (0 leakage)
fold_frame = mpatches.FancyBboxPatch((2.65, 0.25), 7.65, 4.85, boxstyle="round,pad=0.08,rounding_size=0.15", fc="#F8FAFC", ec=CRIMSON, lw=1.3, ls="--")
ax.add_patch(fold_frame)
ax.text(6.48, 4.92, "HỌC ĐỘC LẬP TRONG TỪNG FOLD TRAIN (StratifiedGroupKFold — 0 DATA LEAKAGE)", ha="center", va="center", color=CRIMSON, fontsize=8.6, fontweight="bold")

# Input box
draw_box(0.2, 1.55, 2.15, 2.35, "1. Dữ liệu đầu vào",
         "EMSCAD (17.880 tin)\n• Bỏ in_balanced_dataset\n• Dedup chỉ trên Train\n  (14.150 tin sạch)\n• Bóc HTML giữ MASK*\n• Tách location & 9 cờ HTML\n• 12 cờ tương tác int_*",
         "#EFF6FF", NAVY)

ts_meta = metrics["ft_cluster_test"]
# 3 parallel branches inside fold
draw_box(2.95, 3.35, 3.35, 1.35, "2a. Phân cụm FT-Cluster (OHE)",
         f"• Agglomerative (Cosine + Silhouette)\n  industry ({ts_meta['ind_clusters']} cụm) & dept ({ts_meta['dep_clusters']} cụm)\n• FastText tự train → Fallback P95\n• OHE gọn (~89 cột, Top 10 func/country)",
         "#FFF7ED", AMBER)

draw_box(2.95, 1.80, 3.35, 1.32, "2b. Cờ hành vi, Độ dài & 6 sim_*",
         "• 13 cờ cơ bản + 19 cờ EDA/HTML\n• 2 cột độ dài (MaxAbsScaler)\n• 6 cột Cosine Similarity (FastText\n  X_tfidf @ W, rescale [0, 1])",
         "#ECFDF5", TEAL)

draw_box(2.95, 0.42, 3.35, 1.18, "2c. 5 bộ TF-IDF tách trường",
         "• title (2.5k), profile (4k), desc (8k),\n  requirements (6k), benefits (3k)\n• ngram=(1,2), sublinear_tf, giữ C++/C#",
         "#EFF6FF", BLUE)

# Concat + Sparse matrix
draw_box(6.75, 1.65, 1.70, 2.10, "3. Ghép thưa",
         f"Ma trận CSR\n{ts_meta['n_cols_full']:,} cột\nfloat32\n\nMật độ khác 0:\n~1,58%",
         "#F1F5F9", NAVY)

# Blend Ensemble
draw_box(8.75, 1.35, 1.40, 2.70, "4. Blend",
         "50% LightGBM\n(Sparse)\n+\n30% Calibrated\nLinearSVC\n+\n20% Random\nForest",
         "#FEF2F2", CRIMSON)

# Output + OOF Threshold
draw_box(10.60, 1.55, 2.20, 2.35, "5. Quyết định & Đánh giá",
         f"• Chọn ngưỡng tau tối ưu F1\n  CHỈ TRÊN OOF của Train\n  (tau = {ts_meta['oof_tau']:.4f})\n• Đánh giá 2 kịch bản CV:\n  Group-Desc & Desc+Profile\n• Chấm 1 lần trên Test",
         "#ECFDF5", TEAL)

# Arrows
arr_kw = dict(arrowstyle="-|>", color="#334155", lw=1.3, mutation_scale=12)
for y_t in [4.02, 2.46, 1.01]:
    ax.annotate("", xy=(2.92, y_t), xytext=(2.38, 2.72), arrowprops=arr_kw)
    ax.annotate("", xy=(6.72, 2.70), xytext=(6.33, y_t), arrowprops=arr_kw)
ax.annotate("", xy=(8.72, 2.70), xytext=(8.48, 2.70), arrowprops=arr_kw)
ax.annotate("", xy=(10.57, 2.70), xytext=(10.18, 2.70), arrowprops=arr_kw)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_pipeline_architecture.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 6: Biểu đồ đối chứng tiền xử lý (Ablation Bảng 1 & Bảng 2 trên RF & Linear SVM)
# ==============================================================================
abl1 = pd.DataFrame(metrics["ablation1_blocks"])
abl2 = pd.DataFrame(metrics["ablation2_text_strategy"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

stages_short = ["1. Metadata\ncơ bản", "2. + 5 TF-IDF\nvăn bản", "3. + Cờ EDA\n& HTML/độ dài", "4. Đầy đủ\nFT-Cluster"]
svm_s = abl1[abl1["model"] == "Linear SVM"]["AP"].values
rf_s = abl1[abl1["model"] == "Random Forest"]["AP"].values
x1 = np.arange(len(stages_short))
w = 0.35

b_sv = ax1.bar(x1 - w / 2, svm_s, w, label="Linear SVM (C=0.5)", color=NAVY)
b_rf = ax1.bar(x1 + w / 2, rf_s, w, label="Random Forest (120 cây)", color=TEAL)
for bars in (b_sv, b_rf):
    for b in bars:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax1.set_xticks(x1); ax1.set_xticklabels(stages_short, fontsize=8.8)
ax1.set_ylim(0.35, 0.96)
ax1.set_ylabel("Average Precision (5-Fold Group-Desc)")
ax1.set_title("(a) Ablation 1: Đóng góp từng khối đặc trưng", fontweight="bold", pad=10)
ax1.legend(loc="lower right")

# Panel (b): Ablation 2 — Text view x strategy for RF & Linear SVM (grouped clean bars)
order_views = ["A (Không Text)", "B + FastText Dense", "C + TF-IDF"]
strats = ["original", "balanced", "ROS"]
x2 = np.arange(len(order_views))
offsets = [-0.26, 0.0, 0.26]
colors_st = [NAVY, CRIMSON, AMBER]

# Plot Random Forest (where original vs balanced difference is dramatic!) & overlay Linear SVM markers
rf_a2 = abl2[abl2["model"] == "Random Forest"].set_index(["text_view", "strategy"])
svm_a2 = abl2[abl2["model"] == "Linear SVM"].set_index(["text_view", "strategy"])
for off, st, col in zip(offsets, strats, colors_st):
    vals_rf = [rf_a2.loc[(v, st), "AP"] for v in order_views]
    vals_svm = [svm_a2.loc[(v, st), "AP"] for v in order_views]
    bars = ax2.bar(x2 + off, vals_rf, 0.23, label=f"RF — {st}", color=col, alpha=0.88)
    ax2.scatter(x2 + off, vals_svm, marker="D", s=34, color="white", edgecolor=col, linewidth=1.6, zorder=5,
                label=f"SVM — {st}" if st == "original" else None)
    for b, vr, vs in zip(bars, vals_rf, vals_svm):
        if abs(vs - vr) < 0.04 and vs > vr:
            ax2.text(b.get_x() + b.get_width() / 2, vr - 0.032, f"{vr:.3f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color="white")
        else:
            ax2.text(b.get_x() + b.get_width() / 2, vr + 0.012, f"{vr:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

ax2.set_xticks(x2); ax2.set_xticklabels(["A: Không Text", "B: FastText Dense\n(320 chiều)", "C: 5 TF-IDF\n(23.500 chiều)"], fontsize=8.8)
ax2.set_ylim(0.40, 0.98)
ax2.set_ylabel("Average Precision (5-Fold Group-Desc)")
ax2.set_title("(b) Ablation 2: Biểu diễn Text × Cân bằng lớp (Cột: RF, Kim cương: SVM)", fontweight="bold", pad=10)
ax2.legend(loc="upper left", fontsize=7.6, ncol=2)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_ablation_comparison.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 7: So sánh 7 mô hình trên 2 bộ CV (Group-Desc & Group-Desc+Profile) & hiệu quả chỉnh ngưỡng OOF
# (Số liệu chính xác 100% từ fasttext_clustering_experiment.ipynb nhánh FT-Cluster)
# ==============================================================================
models_cv = [
    ("Complement NB",        0.6301, 0.5620, 0.5292, 0.5422),
    ("LR (balanced)",        0.8279, 0.6634, 0.7194, 0.7594),
    ("LR (C=3.0, orig)",     0.8421, 0.6697, 0.7295, 0.7635),
    ("Calibrated LinearSVC", 0.8542, 0.6815, 0.7521, 0.7941),
    ("Random Forest",        0.8766, 0.6857, 0.6158, 0.8195),
    ("LightGBM (Sparse)",    0.8869, 0.6948, 0.7458, 0.8297),
    ("Blend (LGBM+SVM+RF)",  0.8987, 0.7227, 0.7551, 0.8376),
]
m_lbls = [x[0] for x in models_cv]
ap_d = [x[1] for x in models_cv]
ap_p = [x[2] for x in models_cv]
f1_05 = [x[3] for x in models_cv]
f1_tau = [x[4] for x in models_cv]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
yp = np.arange(len(m_lbls))
h = 0.36

b1 = ax1.barh(yp - h / 2, ap_d, h, label="Group-Desc (mô tả mới)", color=NAVY)
b2 = ax1.barh(yp + h / 2, ap_p, h, label="Group-Desc+Profile (hồ sơ mới)", color=AMBER)
for b in b1:
    v = b.get_width()
    ax1.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
for b in b2:
    v = b.get_width()
    ax1.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#9A3412")
ax1.set_yticks(yp); ax1.set_yticklabels(m_lbls, fontsize=8.8)
ax1.set_xlim(0.45, 1.01)
ax1.set_xlabel("Average Precision (AP)")
ax1.set_title("(a) So sánh AP của 7 mô hình trên 2 bộ 5-Fold CV", fontweight="bold", pad=10)
ax1.legend(loc="lower right", fontsize=8.3)

b3 = ax2.barh(yp - h / 2, f1_05, h, label="F1 tại ngưỡng mặc định 0,5", color=SLATE, alpha=0.8)
b4 = ax2.barh(yp + h / 2, f1_tau, h, label="F1 sau tối ưu ngưỡng OOF (tau)", color=TEAL)
for b in b4:
    v = b.get_width()
    ax2.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#065F46")
ax2.set_yticks(yp); ax2.set_yticklabels([""] * len(m_lbls))
ax2.set_xlim(0.45, 0.96)
ax2.set_xlabel("F1-score lớp lừa đảo (OOF Group-Desc)")
ax2.set_title("(b) Hiệu quả tối ưu ngưỡng OOF (RF nhảy +20,4% F1)", fontweight="bold", pad=10)
ax2.legend(loc="lower right", fontsize=8.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_model_comparison_cv.png", bbox_inches="tight")
plt.close()


# ==============================================================================
# HÌNH 8: Đánh giá cuối cùng trên Hold-out test.csv (PR Curve + Confusion Matrix + Calibration)
# ==============================================================================
y_te = arrs["y_test"]
p_te = arrs["p_test"]
yp_te = arrs["y_pred"]
ts = metrics["ft_cluster_test"]

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))

# (a) PR Curve on Test with locked OOF threshold marker
pr, rc, _ = precision_recall_curve(y_te, p_te)
axes[0].plot(rc, pr, lw=2.3, color=NAVY, label=f"Test AP = {ts['test_ap']:.4f}")
axes[0].scatter([ts["test_rec"]], [ts["test_prec"]], s=65, color=CRIMSON, zorder=5,
                label=f"Ngưỡng OOF τ={ts['oof_tau']:.3f}\n(P={ts['test_prec']:.2%}, R={ts['test_rec']:.2%})")
axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("(a) Đường cong Precision–Recall (Test)", fontweight="bold", fontsize=9.8)
axes[0].legend(loc="lower left", fontsize=8.0)

# (b) Confusion Matrix
cm = confusion_matrix(y_te, yp_te)
im = axes[1].imshow(cm, cmap="Blues")
axes[1].grid(False)
for i in range(2):
    for j in range(2):
        tc = "white" if cm[i, j] > cm.max() / 2 else "#111827"
        axes[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=tc, fontsize=12, fontweight="bold")
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["Dự đoán Thật", "Dự đoán Giả"], fontsize=8.8)
axes[1].set_yticks([0, 1]); axes[1].set_yticklabels(["Nhãn Thật", "Nhãn Giả"], fontsize=8.8)
axes[1].set_title(f"(b) Ma trận nhầm lẫn (F1 = {ts['test_f1']:.4f})", fontweight="bold", fontsize=9.8)

# (c) Calibration Curve (uniform bins show full [0, 1] probability spectrum cleanly!)
pt, pp = calibration_curve(y_te, p_te, n_bins=10, strategy="uniform")
axes[2].plot(pp, pt, "o-", lw=2.1, color=TEAL, label="FT-Cluster + Blend")
axes[2].plot([0, 1], [0, 1], "--", color=SLATE, label="Hiệu chuẩn lý tưởng")
axes[2].set_xlabel("Xác suất dự đoán trung bình"); axes[2].set_ylabel("Tỷ lệ tin giả thực tế")
axes[2].set_title("(c) Độ hiệu chuẩn xác suất (Calibration)", fontweight="bold", fontsize=9.8)
axes[2].legend(loc="upper left", fontsize=8.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_test_eval_curves.png", bbox_inches="tight")
plt.close()

print("SUCCESS: Generated all 8 publication-grade figures (300 DPI) in:", FIG_DIR)
for p in sorted(FIG_DIR.glob("*.png")):
    print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
