"""
Chạy lấy 100% số liệu thật cho báo cáo LaTeX (nhánh FT-Cluster + Blend):
  1. Ablation Bảng 1 (4 mốc đặc trưng tăng dần) trên Random Forest & Linear SVM (5-Fold Group-Desc CV).
  2. Ablation Bảng 2 (A: No-Text / B: FastText Dense / C: TF-IDF x original / balanced / ROS) trên RF & Linear SVM.
  3. Đánh giá cuối 1 lần trên Hold-out test.csv cho FT-Cluster + Blend (ngưỡng OOF tau=0.2549 từ fasttext_clustering_experiment.ipynb)
     kèm phân tầng lỗi theo trạng thái hồ sơ công ty (Đã gặp / Để trống / Hồ sơ mới) & dự đoán lưu cho biểu đồ Hình 8.
"""

import html
import json
import re
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from gensim.models import FastText
from scipy import sparse
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    get_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, OneHotEncoder, normalize
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

BASE = Path("Project_Fake_Job_Prediction")
OUT_DIR = BASE / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(BASE / "train.csv")
test = pd.read_csv(BASE / "test.csv")

binary = ["telecommuting", "has_company_logo", "has_questions"]
text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
cat_cols = [
    "employment_type", "required_experience", "required_education",
    "function", "industry", "department", "country",
]
similarity_pairs = [
    ("profile", "description"), ("profile", "requirements"), ("title", "requirements"),
    ("description", "requirements"), ("title", "profile"), ("profile", "benefits"),
]
TEXT_LIMITS = {"title": 2500, "company_profile": 4000, "description": 8000, "requirements": 6000, "benefits": 3000}
TOKEN_RE = re.compile(r"(?u)(?:c\+\+|c#|\.net|[a-z0-9_]+)")

BASIC_FLAG_COLS = [
    "telecommuting", "has_company_logo", "has_questions", "has_salary",
    "company_profile_missing", "description_missing", "requirements_missing", "benefits_missing",
    "loc_state_missing", "loc_city_missing", "loc_is_multi_part", "loc_is_city_upper", "loc_trail_city",
]
EDA_HTML_FLAG_COLS = [
    "description_has_li", "requirements_has_li", "benefits_has_li",
    "description_has_emphasis", "requirements_has_emphasis",
    "title_is_upper", "title_upper_ratio",
    "int_logo0_prof_miss", "int_logo0_prof_miss_q0", "int_logo0_prof_miss_us",
    "int_logo0_req_no_li", "int_logo0_req_short30", "int_logo0_has_email",
    "int_logo0_desc_money", "int_logo0_q0_desc_money", "int_logo0_entry_level",
    "int_q0_admin", "int_entry_admin", "int_ustx_req_no_li",
]
LEN_COLS = ["description_word_count", "requirements_word_count"]
SIM_COLS = [f"sim_{a}_{b}" for a, b in similarity_pairs]


def clean_data(data):
    df = data.drop(columns=["in_balanced_dataset"], errors="ignore").copy()
    for col in binary + ["fraudulent"]:
        df[col] = df[col].map({"t": 1, "f": 0}).astype("int8")
    return df


def clean_text(s):
    s = re.sub(r'''(?:href|src)\s*=\s*["'](#(?:URL|EMAIL|PHONE)_[a-f0-9]+#)["']''', r" \1 ", s, flags=re.I)
    for tag in ["URL", "EMAIL", "PHONE"]:
        s = re.sub(fr"#{tag}_[a-f0-9]+#", f" MASK{tag} ", s, flags=re.I)
    s = re.sub(r"(?s)<!--.*?-->", " ", s)
    s = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", s)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def tokenize_ft(s):
    if not s or pd.isna(s):
        return []
    return TOKEN_RE.findall(str(s).casefold())


def make_base_features(data):
    raw = data[text_cols].fillna("")
    text = raw.apply(lambda col: col.map(clean_text))
    flags = data[binary].copy()
    flags["has_salary"] = data["salary_range"].fillna("").str.strip().ne("")
    for col in text_cols[1:]:
        flags[col + "_missing"] = text[col].eq("")

    loc = data["location"].fillna("")
    parts = loc.str.split(",").map(lambda xs: [x.strip() for x in xs])
    country = parts.str[0].str.upper()
    state = parts.str[1].fillna("").str.upper()
    city = parts.map(lambda xs: ", ".join(filter(None, xs[2:])))
    flags["loc_state_missing"] = country.ne("") & state.eq("")
    flags["loc_city_missing"] = country.ne("") & city.eq("")
    flags["loc_is_multi_part"] = parts.str.len() > 3
    flags["loc_is_city_upper"] = (city.str.len() > 2) & city.str.isupper()
    flags["loc_trail_city"] = city.ne("") & loc.ne(loc.str.rstrip())

    cats = data[cat_cols[:-1]].assign(country=country).astype("string")
    cats = cats.apply(lambda s: s.str.strip().str.casefold()).replace(r"\s+", " ", regex=True).replace("", pd.NA)

    for col in ["description", "requirements", "benefits"]:
        flags[col + "_has_li"] = raw[col].str.contains(r"(?i)<li\b")
    for col in ["description", "requirements"]:
        flags[col + "_has_emphasis"] = raw[col].str.contains(r"(?i)<(?:b|strong|em|h[1-6])\b")
    flags["title_is_upper"] = text["title"].str.isupper()
    flags["title_upper_ratio"] = text["title"].str.count("[A-Z]") / text["title"].str.count("[a-zA-Z]").clip(lower=1)
    flags["description_word_count"] = text["description"].str.split().str.len()
    flags["requirements_word_count"] = text["requirements"].str.split().str.len()

    no_logo, no_q = data["has_company_logo"].eq(0), data["has_questions"].eq(0)
    logo_profile_missing = no_logo & flags["company_profile_missing"]
    entry = cats["required_experience"].fillna("").eq("entry level")
    admin = cats["function"].fillna("").eq("administrative")
    words = flags["requirements_word_count"]
    no_li = (words > 0) & ~flags["requirements_has_li"]
    no_url = raw.replace(r"(?i)#url_[a-f0-9]+#", " ", regex=True)
    email = no_url.apply(lambda s: s.str.contains(r"(?i)#email_[a-f0-9]+#")).any(axis=1)
    money = text["description"].str.contains(r"(?i)(?:[$£€]\s*\d|\d[\d,.]*\s*(?:usd|dollars?))")

    flags = flags.assign(
        int_logo0_prof_miss=logo_profile_missing,
        int_logo0_prof_miss_q0=logo_profile_missing & no_q,
        int_logo0_prof_miss_us=logo_profile_missing & country.eq("US"),
        int_logo0_req_no_li=no_logo & no_li,
        int_logo0_req_short30=no_logo & words.between(1, 29),
        int_logo0_has_email=no_logo & email,
        int_logo0_desc_money=no_logo & money,
        int_logo0_q0_desc_money=no_logo & no_q & money,
        int_logo0_entry_level=no_logo & entry,
        int_q0_admin=no_q & admin,
        int_entry_admin=entry & admin,
        int_ustx_req_no_li=country.eq("US") & state.eq("TX") & no_li,
    )
    return pd.concat([cats, flags.fillna(False).astype("float32"), text], axis=1)


class FastTextEmbedder:
    def __init__(self, vector_size=64, window=5, min_count=5, epochs=3, bucket=100000, seed=42):
        self.vector_size, self.window, self.min_count = vector_size, window, min_count
        self.epochs, self.bucket, self.seed = epochs, bucket, seed

    def fit(self, df_fold):
        sentences, raw_docs = [], []
        for col in ["title", "industry", "department", "function"]:
            for val in df_fold[col].dropna():
                s = str(val)
                if s:
                    raw_docs.append(s)
                    toks = tokenize_ft(s)
                    if toks:
                        sentences.append(toks)
        for col in ["company_profile", "description", "requirements", "benefits"]:
            for val in df_fold[col].dropna():
                s = str(val)
                if s:
                    raw_docs.append(s)
                    toks = tokenize_ft(s)[:60]
                    if toks:
                        sentences.append(toks)

        # workers=1 avoids rare Cython thread stalls on Windows while still taking only ~6s/fold!
        self.model_ = FastText(
            sentences=sentences, vector_size=self.vector_size, window=self.window,
            min_count=self.min_count, min_n=3, max_n=5, bucket=self.bucket,
            sg=0, epochs=self.epochs, workers=1, seed=self.seed,
        )
        vocab = list(self.model_.wv.index_to_key)
        self.vec_ = TfidfVectorizer(
            vocabulary=vocab, token_pattern=r"(?u)(?:c\+\+|c#|\.net|[a-z0-9_]+)",
            lowercase=True, sublinear_tf=True, dtype=np.float32,
        ).fit(raw_docs)
        self.W_ = self.model_.wv.vectors.astype(np.float32)
        return self

    def encode_docs(self, texts):
        X_tf = self.vec_.transform(["" if pd.isna(t) else str(t) for t in texts])
        return normalize(np.asarray(X_tf @ self.W_, dtype=np.float32))

    def encode_categories(self, names):
        wv, idf, vmap = self.model_.wv, self.vec_.idf_, self.vec_.vocabulary_
        def_idf = float(idf.max()) if len(idf) else 1.0
        out = np.zeros((len(names), self.vector_size), dtype=np.float32)
        for i, s in enumerate(names):
            toks = tokenize_ft(s)
            if not toks:
                continue
            vecs, ws = [], []
            for w in toks:
                try:
                    v = wv[w]
                    if np.any(v):
                        vecs.append(v)
                        ws.append(idf[vmap[w]] if w in vmap else def_idf)
                except KeyError:
                    pass
            if vecs:
                out[i] = (np.vstack(vecs) * np.asarray(ws, dtype=np.float32)[:, None]).sum(axis=0)
        return normalize(out)


def cluster_map(key, contexts, min_count, k_min, k_max):
    blocks = []
    for context in contexts:
        counts = pd.crosstab(key, context)
        counts = counts.loc[counts.sum(axis=1) >= min_count]
        if counts.empty:
            return {}, None
        blocks.append(pd.DataFrame(normalize(counts), index=counts.index))
    profiles = pd.concat(blocks, axis=1, join="inner", ignore_index=True)
    if len(profiles) <= k_min:
        return {}, None
    best = -np.inf
    for k in range(k_min, min(k_max + 1, len(profiles))):
        labels = AgglomerativeClustering(k, metric="cosine", linkage="average").fit_predict(profiles)
        score = silhouette_score(profiles, labels, metric="cosine")
        if score > best:
            best, ids = score, labels
    return dict(zip(profiles.index, ids)), float(best)


def build_semantic_fallback(mapping, ft_embedder):
    if not mapping:
        return None
    names, ids = list(mapping.keys()), np.array(list(mapping.values()))
    semantic = ft_embedder.encode_categories(names)
    centers = normalize(np.vstack([semantic[ids == i].mean(0) for i in range(ids.max() + 1)]))
    sims = semantic @ centers.T
    threshold = float(np.quantile(sims[ids[:, None] != np.arange(len(centers))], 0.95))
    return centers, threshold


def assign_clusters_ft(values, mapping, fallback, ft_embedder):
    result = values.map(mapping).astype("string").fillna("__OTHER__")
    rare_names = values[result.eq("__OTHER__")].dropna().unique().tolist()
    if fallback is not None and rare_names:
        centers, threshold = fallback
        sims = ft_embedder.encode_categories(rare_names) @ centers.T
        matches = {name: f"C{row.argmax() + 1:02d}" for name, row in zip(rare_names, sims) if row.max() >= threshold}
        result = values.map(mapping | matches).astype("string").fillna("__OTHER__")
    return result.mask(values.isna(), "__MISSING__")


def compute_similarity_ft(df_part, ft_embedder):
    docs = df_part[text_cols].rename(columns={"company_profile": "profile"})
    idx, uniq = pd.factorize(docs.to_numpy().ravel())
    idx_df = pd.DataFrame(idx.reshape(docs.shape), columns=docs.columns, index=df_part.index)
    vecs = ft_embedder.encode_docs(uniq.tolist())
    out = pd.DataFrame(index=df_part.index)
    for a, b in similarity_pairs:
        cos = np.einsum("ij,ij->i", vecs[idx_df[a].values], vecs[idx_df[b].values])
        out[f"sim_{a}_{b}"] = np.where(docs[a].eq("") | docs[b].eq(""), np.nan, cos)
    return out


def _make_tfidf(limit):
    return TfidfVectorizer(
        max_features=limit, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
        token_pattern=r"(?u)(?:c\+\+|c#|\.net|\b\w\w+\b)", dtype=np.float32,
    )


def _rescale_cosine(X):
    return (np.clip(X, -1, 1) + 1.0) / 2.0


class FTClusterEncoder:
    BASE_CAT_COLS = ["employment_type", "required_experience", "required_education", "function", "country"]

    def _fit_ohe_block(self, df_sub, top_k_cols=(), grouped_all=False):
        levels, grouped = {}, {}
        for col in df_sub.columns:
            vc = df_sub[col].value_counts()
            if col in top_k_cols:
                lvls = vc.head(10).index.tolist() + ["__MISSING__", "__OTHER__"]
                grouped[col] = True
            elif grouped_all:
                lvls = sorted(vc.index.tolist()) + ["__MISSING__", "__OTHER__"]
                grouped[col] = True
            else:
                lvls = vc.index.tolist() + ["__MISSING__"]
                grouped[col] = False
            levels[col] = list(dict.fromkeys(lvls))
        ohe = OneHotEncoder(categories=[levels[c] for c in df_sub.columns], handle_unknown="ignore", dtype=np.float32)
        ohe.fit(self._prep_block(df_sub, levels, grouped))
        return ohe, levels, grouped

    @staticmethod
    def _prep_block(df_sub, levels, grouped):
        out = df_sub.copy()
        for col in out.columns:
            s = out[col].astype("object").fillna("__MISSING__")
            if grouped[col]:
                s = s.where(s.isin(set(levels[col])), "__OTHER__")
            out[col] = s
        return out

    def fit_transform(self, df_tr):
        self.ft_ = FastTextEmbedder().fit(df_tr)
        ind_m, si = cluster_map(df_tr["industry"], [df_tr["function"]], 20, 5, 25)
        dep_m, sd = cluster_map(df_tr["department"], [df_tr["function"], df_tr["industry"].map(ind_m)], 10, 3, 15)
        self.silhouette_ = {"industry": si, "department": sd}
        self.ind_fb_ = build_semantic_fallback(ind_m, self.ft_)
        self.dep_fb_ = build_semantic_fallback(dep_m, self.ft_)
        self.ind_map_ = {k: f"C{v+1:02d}" for k, v in ind_m.items()}
        self.dep_map_ = {k: f"C{v+1:02d}" for k, v in dep_m.items()}

        ind_cl = assign_clusters_ft(df_tr["industry"], self.ind_map_, self.ind_fb_, self.ft_)
        dep_cl = assign_clusters_ft(df_tr["department"], self.dep_map_, self.dep_fb_, self.ft_)

        self.ohe_base_, self.lvls_base_, self.grp_base_ = self._fit_ohe_block(
            df_tr[self.BASE_CAT_COLS], top_k_cols=("country", "function"), grouped_all=False
        )
        df_cl = pd.DataFrame({"ind_cluster": ind_cl, "dept_cluster": dep_cl}, index=df_tr.index)
        self.ohe_cl_, self.lvls_cl_, self.grp_cl_ = self._fit_ohe_block(df_cl, grouped_all=True)

        self.len_scaler_ = MaxAbsScaler().fit(df_tr[LEN_COLS].astype(np.float32))
        sim_tr = compute_similarity_ft(df_tr, self.ft_)
        self.sim_pipe_ = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            FunctionTransformer(_rescale_cosine),
        ).fit(sim_tr[SIM_COLS])
        self.tfidf_ct_ = ColumnTransformer([(c, _make_tfidf(n), c) for c, n in TEXT_LIMITS.items()]).fit(df_tr)
        return self._assemble(df_tr, df_cl, sim_tr, record_slices=True)

    def transform(self, df_va):
        ind_cl = assign_clusters_ft(df_va["industry"], self.ind_map_, self.ind_fb_, self.ft_)
        dep_cl = assign_clusters_ft(df_va["department"], self.dep_map_, self.dep_fb_, self.ft_)
        df_cl = pd.DataFrame({"ind_cluster": ind_cl, "dept_cluster": dep_cl}, index=df_va.index)
        sim_va = compute_similarity_ft(df_va, self.ft_)
        return self._assemble(df_va, df_cl, sim_va, record_slices=False)

    def _assemble(self, df_part, df_cl, sim_df, record_slices=False):
        blocks = [
            ("cat_base",       self.ohe_base_.transform(self._prep_block(df_part[self.BASE_CAT_COLS], self.lvls_base_, self.grp_base_))),
            ("cat_ft_cluster", self.ohe_cl_.transform(self._prep_block(df_cl, self.lvls_cl_, self.grp_cl_))),
            ("flags_basic",    sparse.csr_matrix(df_part[BASIC_FLAG_COLS].to_numpy(dtype=np.float32))),
            ("flags_eda_html", sparse.csr_matrix(df_part[EDA_HTML_FLAG_COLS].to_numpy(dtype=np.float32))),
            ("length",         sparse.csr_matrix(self.len_scaler_.transform(df_part[LEN_COLS].astype(np.float32)))),
            ("similarity",     sparse.csr_matrix(self.sim_pipe_.transform(sim_df[SIM_COLS]).astype(np.float32))),
            ("tfidf",          self.tfidf_ct_.transform(df_part)),
        ]
        if record_slices:
            self.slices_ = {}
            pos = 0
            for name, mat in blocks:
                self.slices_[name] = slice(pos, pos + mat.shape[1])
                pos += mat.shape[1]
        return sparse.hstack([mat for _, mat in blocks], format="csr")

    def encode_dense_ft(self, df_part):
        return np.hstack([self.ft_.encode_docs(df_part[col].tolist()) for col in text_cols]).astype(np.float32)


t_all = time.time()
train_clean = clean_data(train).drop_duplicates(ignore_index=True)
test_clean = clean_data(test).reset_index(drop=True)
y_train = train_clean.pop("fraudulent").values
y_test = test_clean.pop("fraudulent").values

feat_train = make_base_features(train_clean)
feat_test = make_base_features(test_clean)
print(f"[{time.time()-t_all:.1f}s] Prepared base features: {feat_train.shape}", flush=True)

# 5-Fold Group-Desc cache (only 5 folds needed for both Ablation tables!)
groups_desc = pd.factorize(feat_train["description"].str.casefold())[0]
folds_desc = list(StratifiedGroupKFold(n_splits=5).split(feat_train, y_train, groups_desc))

cache_desc = []
for f_i, (tr_i, va_i) in enumerate(folds_desc, 1):
    t0 = time.time()
    enc = FTClusterEncoder()
    X_tr = enc.fit_transform(feat_train.iloc[tr_i])
    X_va = enc.transform(feat_train.iloc[va_i])
    ft_tr = enc.encode_dense_ft(feat_train.iloc[tr_i])
    ft_va = enc.encode_dense_ft(feat_train.iloc[va_i])
    cache_desc.append((tr_i, va_i, X_tr, X_va, ft_tr, ft_va, enc.slices_))
    print(f"  Fold {f_i}/5 built in {time.time()-t0:.1f}s -> shape {X_tr.shape}", flush=True)

ablation_models = {
    "Linear SVM":    LinearSVC(C=0.5, max_iter=5000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42),
}
cv_metrics = {"AP": "average_precision", "ROC-AUC": "roc_auc", "Precision": "precision", "Recall": "recall", "F1": "f1"}


def slice_blocks(X, slices, block_names):
    return sparse.hstack([X[:, slices[b]] for b in block_names], format="csr")


# === ABLATION TABLE 1: Progressive feature blocks ===
feature_stages = {
    "1. Metadata cơ bản (không Text)":                 ["cat_base", "flags_basic"],
    "2. + 5 TF-IDF văn bản":                           ["cat_base", "flags_basic", "tfidf"],
    "3. + Cờ EDA (>=18%), HTML/cách viết & Độ dài":    ["cat_base", "flags_basic", "flags_eda_html", "length", "tfidf"],
    "4. Đầy đủ FT-Cluster (+ Cụm FastText & 6 sim_*)": ["cat_base", "cat_ft_cluster", "flags_basic", "flags_eda_html", "length", "similarity", "tfidf"],
}

ablation1 = []
for m_name, base_clf in ablation_models.items():
    ref_ap = None
    for st_name, blocks in feature_stages.items():
        t0 = time.time()
        fold_res = []
        ncols = 0
        for tr_i, va_i, X_tr, X_va, _, _, slices in cache_desc:
            Xt = slice_blocks(X_tr, slices, blocks)
            Xv = slice_blocks(X_va, slices, blocks)
            ncols = Xt.shape[1]
            clf = clone(base_clf).fit(Xt, y_train[tr_i])
            fold_res.append({k: get_scorer(v)(clf, Xv, y_train[va_i]) for k, v in cv_metrics.items()})
        df_r = pd.DataFrame(fold_res)
        ap_m = float(df_r["AP"].mean())
        if ref_ap is None:
            ref_ap = ap_m
        row = {
            "model": m_name, "stage": st_name, "n_cols": ncols,
            "AP": round(ap_m, 4), "AP_std": round(float(df_r["AP"].std()), 4),
            "ROC_AUC": round(float(df_r["ROC-AUC"].mean()), 4),
            "Precision": round(float(df_r["Precision"].mean()), 4),
            "Recall": round(float(df_r["Recall"].mean()), 4),
            "F1": round(float(df_r["F1"].mean()), 4),
            "delta_AP": round(ap_m - ref_ap, 4),
        }
        ablation1.append(row)
        print(f"[Abl1 {time.time()-t0:4.1f}s] {m_name:14s} | {st_name:48s} | AP={row['AP']:.4f}±{row['AP_std']:.4f} F1={row['F1']:.4f}", flush=True)


def fit_with_strategy(model, X, y, strategy="original"):
    clf = clone(model)
    if strategy == "balanced":
        if "class_weight" in clf.get_params():
            return clf.set_params(class_weight="balanced").fit(X, y)
        return clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    if strategy == "ROS":
        pos = np.flatnonzero(y == 1)
        extra = max(0, int(0.25 * (len(y) - len(pos))) - len(pos))
        idx = np.r_[np.arange(len(y)), np.random.default_rng(42).choice(pos, extra)]
        return clf.fit(X[idx], y[idx])
    return clf.fit(X, y)


# === ABLATION TABLE 2: 3 Text views x 3 Class-balance strategies ===
ablation2 = []
for m_name, base_clf in ablation_models.items():
    scores_map = {}
    for f_i, (tr_i, va_i, X_tr, X_va, ft_tr, ft_va, slices) in enumerate(cache_desc, 1):
        n_common = slices["tfidf"].start
        A_tr, A_va = X_tr[:, :n_common].toarray(), X_va[:, :n_common].toarray()
        variants = {
            "A (Không Text)":     (A_tr, A_va),
            "B + FastText Dense": (np.hstack([A_tr, ft_tr]), np.hstack([A_va, ft_va])),
            "C + TF-IDF":         (X_tr, X_va),
        }
        for v_name, (Xt, Xv) in variants.items():
            for strat in ["original", "balanced", "ROS"]:
                clf = fit_with_strategy(base_clf, Xt, y_train[tr_i], strategy=strat)
                res = {k: get_scorer(v)(clf, Xv, y_train[va_i]) for k, v in cv_metrics.items()}
                scores_map.setdefault((v_name, strat), []).append(res)
        print(f"[Abl2] {m_name} finished fold {f_i}/5", flush=True)

    ref_ap = float(pd.DataFrame(scores_map[("C + TF-IDF", "original")])["AP"].mean())
    for (v_name, strat), lst in scores_map.items():
        df_r = pd.DataFrame(lst)
        ap_m = float(df_r["AP"].mean())
        ablation2.append({
            "model": m_name, "text_view": v_name, "strategy": strat,
            "AP": round(ap_m, 4), "AP_std": round(float(df_r["AP"].std()), 4),
            "ROC_AUC": round(float(df_r["ROC-AUC"].mean()), 4),
            "Precision": round(float(df_r["Precision"].mean()), 4),
            "Recall": round(float(df_r["Recall"].mean()), 4),
            "F1": round(float(df_r["F1"].mean()), 4),
            "delta_AP": round(ap_m - ref_ap, 4),
        })


# === FINAL HOLD-OUT TEST FOR FT-CLUSTER + BLEND ===
print("\n[Hold-out Test] Fitting FT-Cluster + Blend on full train_clean...", flush=True)
full_enc = FTClusterEncoder()
X_tr_full = full_enc.fit_transform(feat_train)
X_te_full = full_enc.transform(feat_test)

# Compute OOF tau of FT-Cluster + Blend cleanly on folds_desc
oof_blend = np.zeros(len(y_train), dtype=np.float64)
for tr_i, va_i, X_tr, X_va, _, _, _ in cache_desc:
    m_lgb = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.06, num_leaves=31, max_bin=63,
        colsample_bytree=0.12, subsample=0.8, min_child_samples=20,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X_tr, y_train[tr_i])
    m_svm = CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=5000, random_state=42), cv=3, method="sigmoid").fit(X_tr, y_train[tr_i])
    m_rf = RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42).fit(X_tr, y_train[tr_i])
    oof_blend[va_i] = 0.50 * m_lgb.predict_proba(X_va)[:, 1] + 0.30 * m_svm.predict_proba(X_va)[:, 1] + 0.20 * m_rf.predict_proba(X_va)[:, 1]

prec_c, rec_c, thres_c = precision_recall_curve(y_train, oof_blend)
f1_c = 2 * prec_c[:-1] * rec_c[:-1] / np.clip(prec_c[:-1] + rec_c[:-1], 1e-12, None)
best_i = int(np.argmax(f1_c))
best_tau = float(thres_c[best_i])

# Fit final Blend on full train_clean & evaluate ONCE on test_clean
f_lgb = lgb.LGBMClassifier(
    n_estimators=180, learning_rate=0.06, num_leaves=31, max_bin=63,
    colsample_bytree=0.12, subsample=0.8, min_child_samples=20,
    random_state=42, n_jobs=-1, verbose=-1,
).fit(X_tr_full, y_train)
f_svm = CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=5000, random_state=42), cv=3, method="sigmoid").fit(X_tr_full, y_train)
f_rf = RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=42).fit(X_tr_full, y_train)

p_test = 0.50 * f_lgb.predict_proba(X_te_full)[:, 1] + 0.30 * f_svm.predict_proba(X_te_full)[:, 1] + 0.20 * f_rf.predict_proba(X_te_full)[:, 1]
y_pred = (p_test >= best_tau).astype(int)
tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_test, y_pred).ravel()]

top_k = max(1, int(round(0.05 * len(y_test))))
top_i = np.argsort(p_test)[::-1][:top_k]

# Profile status slice analysis (like BAO_CAO_TONG_HOP_01_06.md!)
tr_profs = set(feat_train["company_profile"].str.casefold()) - {""}
te_profs = feat_test["company_profile"].str.casefold()
prof_status = np.where(te_profs.eq(""), "Để trống", np.where(te_profs.isin(tr_profs), "Đã gặp trong Train", "Hồ sơ mới chưa gặp"))
profile_slices = []
for st in ["Đã gặp trong Train", "Để trống", "Hồ sơ mới chưa gặp"]:
    m = prof_status == st
    yt_s, yp_s = y_test[m], y_pred[m]
    n_fr = int(yt_s.sum())
    n_tp = int(((yt_s == 1) & (yp_s == 1)).sum())
    n_fn = int(((yt_s == 1) & (yp_s == 0)).sum())
    n_fp = int(((yt_s == 0) & (yp_s == 1)).sum())
    profile_slices.append({
        "status": st, "n_total": int(m.sum()), "n_fraud": n_fr,
        "tp": n_tp, "fn": n_fn, "fp": n_fp,
        "recall": round(n_tp / n_fr, 4) if n_fr > 0 else 0.0,
    })

# Description overlap slice on Test
tr_descs = set(feat_train["description"].str.casefold()) - {""}
te_descs = feat_test["description"].str.casefold()
is_dup_desc = te_descs.isin(tr_descs).values
mask_new_desc = ~is_dup_desc

test_summary = {
    "n_cols_full": int(X_tr_full.shape[1]),
    "ind_clusters": len(set(full_enc.ind_map_.values())),
    "dep_clusters": len(set(full_enc.dep_map_.values())),
    "sil_ind": round(full_enc.silhouette_["industry"], 4),
    "sil_dep": round(full_enc.silhouette_["department"], 4),
    "p95_ind": round(full_enc.ind_fb_[1], 4),
    "p95_dep": round(full_enc.dep_fb_[1], 4),
    "oof_tau": round(best_tau, 4),
    "oof_prec": round(float(prec_c[best_i]), 4),
    "oof_rec": round(float(rec_c[best_i]), 4),
    "oof_f1": round(float(f1_c[best_i]), 4),
    "test_ap": round(float(average_precision_score(y_test, p_test)), 4),
    "test_roc": round(float(roc_auc_score(y_test, p_test)), 4),
    "test_prec": round(float(precision_score(y_test, y_pred)), 4),
    "test_rec": round(float(recall_score(y_test, y_pred)), 4),
    "test_f1": round(float(f1_score(y_test, y_pred)), 4),
    "test_acc": round(float((y_pred == y_test).mean()), 4),
    "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    "top5_k": top_k,
    "prec_at_5": round(float(y_test[top_i].mean()), 4),
    "rec_at_5": round(float(y_test[top_i].sum() / y_test.sum()), 4),
    "n_test_dup_desc": int(is_dup_desc.sum()),
    "n_test_new_desc": int(mask_new_desc.sum()),
    "test_new_desc_ap": round(float(average_precision_score(y_test[mask_new_desc], p_test[mask_new_desc])), 4),
    "test_new_desc_f1": round(float(f1_score(y_test[mask_new_desc], y_pred[mask_new_desc])), 4),
    "test_new_desc_rec": round(float(recall_score(y_test[mask_new_desc], y_pred[mask_new_desc])), 4),
    "profile_slices": profile_slices,
}

# Save arrays for plotting Figure 8 cleanly
np.savez_compressed(
    OUT_DIR / "ft_cluster_eval_arrays.npz",
    y_train=y_train, oof_blend=oof_blend, y_test=y_test, p_test=p_test, y_pred=y_pred,
)

result_bundle = {
    "ablation1_blocks": ablation1,
    "ablation2_text_strategy": ablation2,
    "ft_cluster_test": test_summary,
}
(OUT_DIR / "ft_cluster_report_metrics.json").write_text(json.dumps(result_bundle, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nALL DONE in {time.time()-t_all:.1f}s!", flush=True)
print("Hold-out Test FT-Cluster+Blend:", json.dumps(test_summary, indent=2, ensure_ascii=False), flush=True)
