import streamlit as st
import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB, ComplementNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_score, recall_score, f1_score
)
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import math
from collections import Counter

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Naive Bayes Classifier", page_icon="📬", layout="wide")

st.title("📬 Naive Bayes Classifier")
st.markdown("A complete ML app implementing **Naive Bayes Algorithm** — Bayes' Theorem, Conditional Probability & More")
st.markdown("---")

# ── Entropy Helper ────────────────────────────────────────────────────────────
def calc_entropy(labels):
    n = len(labels)
    if n == 0:
        return 0
    counts = Counter(labels)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)

# ── Load Dataset ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    file_path = os.path.join(os.path.dirname(__file__), "naive_bayes_data.txt")
    df = pd.read_csv(file_path)
    return df

df_raw = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Model Settings")
nb_type    = st.sidebar.selectbox("NB Variant", ["GaussianNB", "BernoulliNB", "ComplementNB"], index=0)
test_size  = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05)
var_smooth = st.sidebar.select_slider(
    "Var Smoothing (GaussianNB)",
    options=[1e-11, 1e-10, 1e-9, 1e-8, 1e-7],
    value=1e-9
)

st.sidebar.markdown("---")
st.sidebar.header("📂 Upload Your Own Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file:
    df_raw = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ Custom dataset loaded!")

df = df_raw.copy()

# ── Preprocess ────────────────────────────────────────────────────────────────
feature_cols = df.columns[:-1].tolist()
target_col   = df.columns[-1]

le = LabelEncoder()
df_encoded = df.copy()
for col in df.columns:
    if df[col].dtype == object:
        df_encoded[col] = LabelEncoder().fit_transform(df[col].astype(str))

le.fit(df[target_col].astype(str))
X = df_encoded[feature_cols].values.astype(float)
y = le.transform(df[target_col].astype(str))
target_classes = le.classes_

scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=42, stratify=y
)

# ── Build Model ───────────────────────────────────────────────────────────────
def build_and_predict(variant, X_tr, X_te, y_tr, var_s=1e-9):
    if variant == "GaussianNB":
        m = GaussianNB(var_smoothing=var_s)
        m.fit(X_tr, y_tr)
        return m, m.predict(X_te), m.predict_proba(X_te)
    elif variant == "BernoulliNB":
        Xb_tr = (X_tr > 0).astype(int)
        Xb_te = (X_te > 0).astype(int)
        m = BernoulliNB()
        m.fit(Xb_tr, y_tr)
        return m, m.predict(Xb_te), m.predict_proba(Xb_te)
    elif variant == "ComplementNB":
        Xc_tr = np.abs(X_tr)
        Xc_te = np.abs(X_te)
        m = ComplementNB()
        m.fit(Xc_tr, y_tr)
        return m, m.predict(Xc_te), m.predict_proba(Xc_te)

model, y_pred, y_proba = build_and_predict(nb_type, X_train, X_test, y_train, var_smooth)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)

COLORS = ["#e63946", "#2a9d8f", "#4C72B0", "#e9c46a"]

# ═══════════════════════════════ TABS ═════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset", "📈 Visualizations", "🧮 NB Concepts", "📉 Model Results", "🔮 Predict"
])

# ══════════════════ TAB 1 — DATASET ══════════════════════════════════════════
with tab1:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows",     df.shape[0])
    c2.metric("Total Features", len(feature_cols))
    c3.metric("Classes",        df[target_col].nunique())
    c4.metric("Missing Values", df.isnull().sum().sum())

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(df[feature_cols].describe(), use_container_width=True)

    st.subheader("Class Distribution")
    vc = df[target_col].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3))
    vc.plot(kind="bar", ax=ax, color=COLORS[:len(vc)], edgecolor="white")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of '{target_col}'")
    for i, v in enumerate(vc.values):
        ax.text(i, v + 0.5, str(v), ha="center", fontweight="bold")
    plt.xticks(rotation=0)
    st.pyplot(fig)

    st.subheader("Feature Value Distributions")
    for feat in feature_cols[:6]:
        st.markdown(f"**{feat}** — Unique values: `{df[feat].nunique()}`")
        st.bar_chart(df[feat].value_counts())

# ══════════════════ TAB 2 — VISUALIZATIONS ═══════════════════════════════════
with tab2:
    top_feats = feature_cols[:4]

    st.subheader("Feature Distributions by Class")
    fig2, axes = plt.subplots(1, len(top_feats), figsize=(5 * len(top_feats), 4))
    if len(top_feats) == 1:
        axes = [axes]
    for i, feat in enumerate(top_feats):
        for j, cls in enumerate(target_classes):
            mask   = df[target_col].astype(str) == str(cls)
            subset = df.loc[mask, feat]
            axes[i].hist(subset, bins=15, alpha=0.65, label=str(cls),
                         color=COLORS[j % len(COLORS)], edgecolor="white")
        axes[i].set_title(feat, fontsize=10)
        axes[i].legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig2)

    st.subheader("Correlation Heatmap")
    fig3, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(df[feature_cols].corr(), annot=(len(feature_cols) <= 10),
                fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.4)
    ax.set_title("Feature Correlation Matrix")
    st.pyplot(fig3)

    st.subheader("🌐 Decision Boundary — PCA 2D")
    st.caption("Data reduced to 2D via PCA to visualize Naive Bayes decision regions.")
    pca   = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    X_tr_p, X_te_p, y_tr_p, y_te_p = train_test_split(
        X_pca, y, test_size=test_size, random_state=42, stratify=y
    )
    gnb2d = GaussianNB()
    gnb2d.fit(X_tr_p, y_tr_p)
    x_mn, x_mx = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_mn, y_mx = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_mn, x_mx, 300),
                         np.linspace(y_mn, y_mx, 300))
    Z = gnb2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig4, ax = plt.subplots(figsize=(9, 6))
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    for j, cls in enumerate(target_classes):
        mask = y == j
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   label=str(cls), color=COLORS[j % len(COLORS)],
                   edgecolors="white", s=55, alpha=0.85)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.set_title("Naive Bayes Decision Boundary (PCA 2D)")
    ax.legend()
    st.pyplot(fig4)

    st.subheader("Boxplots — Top 4 Features")
    fig5, axes2 = plt.subplots(1, len(top_feats), figsize=(5 * len(top_feats), 5))
    if len(top_feats) == 1:
        axes2 = [axes2]
    for i, feat in enumerate(top_feats):
        df.boxplot(column=feat, by=target_col, ax=axes2[i],
                   boxprops=dict(color="#4C72B0"),
                   medianprops=dict(color="#e63946", linewidth=2))
        axes2[i].set_title(feat)
        axes2[i].set_xlabel("")
    plt.suptitle("")
    plt.tight_layout()
    st.pyplot(fig5)

# ══════════════════ TAB 3 — NB CONCEPTS ══════════════════════════════════════
with tab3:
    st.subheader("🧮 How Naive Bayes Works")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("""
### What is Naive Bayes?
**Naive Bayes** is a probabilistic classifier based on **Bayes' Theorem**.
It's called *"naive"* because it assumes all features are **conditionally independent**
given the class label — a simplification that works surprisingly well in practice!

---

### Bayes' Theorem
$$P(C \\ | \\ X) = \\frac{P(X \\ | \\ C) \\times P(C)}{P(X)}$$

| Symbol | Meaning |
|--------|---------|
| P(C \\| X) | **Posterior** — class probability given features |
| P(X \\| C) | **Likelihood** — feature probability given class |
| P(C) | **Prior** — class probability in training data |
| P(X) | **Evidence** — constant, ignored in prediction |

---

### NB Variants
| Variant | Best For |
|---------|----------|
| **GaussianNB** | Continuous features (normal distribution) |
| **MultinomialNB** | Word/token counts (text classification) |
| **BernoulliNB** | Binary/boolean features |
| **ComplementNB** | Imbalanced text classification |

---

### Why Use Naive Bayes?
- ⚡ Very fast to train and predict
- 📦 Works well with small datasets
- 🔢 Handles multi-class naturally
- 📝 Excellent for text classification (spam detection)
        """)

    with col_r:
        # Prior probability bar chart
        class_probs = df[target_col].value_counts(normalize=True)
        fig6, axes3 = plt.subplots(2, 1, figsize=(6, 7))
        axes3[0].bar(class_probs.index.astype(str), class_probs.values,
                     color=COLORS[:len(class_probs)], edgecolor="white")
        axes3[0].set_title("Prior Probabilities  P(C)", fontsize=12, fontweight="bold")
        axes3[0].set_ylabel("Probability")
        for i, v in enumerate(class_probs.values):
            axes3[0].text(i, v + 0.005, f"{v:.4f}", ha="center", fontsize=11)

        # Likelihood plot for first feature
        feat0 = feature_cols[0]
        for j, cls in enumerate(target_classes):
            mask   = df[target_col].astype(str) == str(cls)
            subset = df.loc[mask, feat0]
            axes3[1].hist(subset, bins=15, alpha=0.65, label=str(cls),
                          color=COLORS[j % len(COLORS)], edgecolor="white", density=True)
        axes3[1].set_title(f"Likelihood  P({feat0} | Class)", fontsize=12, fontweight="bold")
        axes3[1].set_xlabel(feat0)
        axes3[1].set_ylabel("Density")
        axes3[1].legend()
        plt.tight_layout()
        st.pyplot(fig6)

    # ── Prior probabilities table ─────────────────────────────────────────
    st.subheader("Prior Probabilities Table")
    prior_df = pd.DataFrame({
        "Class":       df[target_col].value_counts().index.astype(str),
        "Count":       df[target_col].value_counts().values,
        "Prior P(C)":  [f"{p:.6f}" for p in df[target_col].value_counts(normalize=True).values],
        "Entropy":     [f"{calc_entropy(df[df[target_col].astype(str) == str(c)][target_col]):.4f}"
                        for c in df[target_col].value_counts().index]
    })
    st.dataframe(prior_df, use_container_width=True)

    # ── Entropy ──────────────────────────────────────────────────────────
    total_entropy = calc_entropy(df[target_col])
    st.info(f"**Overall Dataset Entropy:** `{total_entropy:.4f}` bits")

    # ── Conditional probability per feature ──────────────────────────────
    st.subheader("Conditional Probabilities per Feature")
    sel_feat = st.selectbox("Select Feature to Inspect", feature_cols)
    cond_rows = []
    for val in sorted(df[sel_feat].unique()):
        subset = df[df[sel_feat] == val]
        for cls in target_classes:
            p = (subset[target_col].astype(str) == str(cls)).sum() / len(subset) if len(subset) > 0 else 0
            cond_rows.append({
                "Feature Value": val,
                "Class":         cls,
                f"P(Class={cls} | {sel_feat}={val})": round(p, 4)
            })
    cond_df = pd.DataFrame(cond_rows)
    st.dataframe(cond_df, use_container_width=True)

    # ── Cross-validation ─────────────────────────────────────────────────
    st.subheader("Cross-Validation Scores (5-Fold)")
    cv_scores = cross_val_score(GaussianNB(var_smoothing=var_smooth), X_scaled, y,
                                cv=5, scoring="accuracy")
    cv_df = pd.DataFrame({
        "Fold":     [f"Fold {i+1}" for i in range(5)],
        "Accuracy": [f"{s*100:.2f}%" for s in cv_scores]
    })
    st.dataframe(cv_df, use_container_width=True)
    st.success(f"Mean CV Accuracy: **{cv_scores.mean()*100:.2f}%** ± {cv_scores.std()*100:.2f}%")

# ══════════════════ TAB 4 — MODEL RESULTS ════════════════════════════════════
with tab4:
    st.subheader("Model Performance Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Accuracy",  f"{accuracy*100:.2f}%")
    c2.metric("🎯 Precision", f"{precision*100:.2f}%")
    c3.metric("🎯 Recall",    f"{recall*100:.2f}%")
    c4.metric("🎯 F1 Score",  f"{f1*100:.2f}%")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig7, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_classes, yticklabels=target_classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig7)

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=target_classes,
                                   output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

    # ROC Curve — binary only
    if len(target_classes) == 2:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        fig8, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC = {roc_auc:.4f}")
        ax.fill_between(fpr, tpr, alpha=0.1, color="#4C72B0")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — Naive Bayes")
        ax.legend()
        st.pyplot(fig8)

    # ── Variant comparison ─────────────────────────────────────────────────
    st.subheader("NB Variant Comparison — Accuracy")
    variants    = ["GaussianNB", "BernoulliNB", "ComplementNB"]
    v_acc       = []
    for v in variants:
        _, vp, _ = build_and_predict(v, X_train, X_test, y_train, var_smooth)
        v_acc.append(accuracy_score(y_test, vp) * 100)
    fig9, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(variants, v_acc, color=["#4C72B0", "#2a9d8f", "#e9c46a"], edgecolor="white")
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy Comparison — NB Variants")
    ax.set_ylim(0, 115)
    st.pyplot(fig9)

    # ── Accuracy vs Var Smoothing ──────────────────────────────────────────
    st.subheader("Accuracy vs Var Smoothing (GaussianNB)")
    smooth_vals = [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]
    smooth_acc  = []
    for s in smooth_vals:
        m = GaussianNB(var_smoothing=s)
        m.fit(X_train, y_train)
        smooth_acc.append(accuracy_score(y_test, m.predict(X_test)) * 100)
    fig10, ax = plt.subplots(figsize=(7, 4))
    ax.plot([str(s) for s in smooth_vals], smooth_acc,
            marker="o", color="#4C72B0", linewidth=2)
    ax.axvline(x=str(var_smooth), color="red", linestyle="--",
               label=f"Current = {var_smooth}")
    ax.set_xlabel("Var Smoothing")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Var Smoothing")
    ax.legend()
    plt.xticks(rotation=15)
    st.pyplot(fig10)

    # ── Accuracy vs Test Size ──────────────────────────────────────────────
    st.subheader("Accuracy vs Test Split Size")
    split_vals = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    split_acc  = []
    for s in split_vals:
        Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=s,
                                               random_state=42, stratify=y)
        m = GaussianNB(var_smoothing=var_smooth)
        m.fit(Xtr, ytr)
        split_acc.append(accuracy_score(yte, m.predict(Xte)) * 100)
    fig11, ax = plt.subplots(figsize=(7, 4))
    ax.plot([str(s) for s in split_vals], split_acc,
            marker="s", color="#2a9d8f", linewidth=2)
    ax.axvline(x=str(test_size), color="red", linestyle="--",
               label=f"Current = {test_size}")
    ax.set_xlabel("Test Size")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Test Split Size")
    ax.legend()
    st.pyplot(fig11)

# ══════════════════ TAB 5 — PREDICT ══════════════════════════════════════════
with tab5:
    st.subheader("🔮 Make a Prediction")
    st.markdown("Adjust the feature values and click **Predict** to see the result.")

    input_vals = []
    num_cols   = 3
    row_groups = [feature_cols[i:i+num_cols] for i in range(0, len(feature_cols), num_cols)]

    for row_feats in row_groups:
        cols = st.columns(num_cols)
        for i, feat in enumerate(row_feats):
            min_v  = float(df_encoded[feat].min())
            max_v  = float(df_encoded[feat].max())
            mean_v = float(df_encoded[feat].mean())
            step_v = round((max_v - min_v) / 100, 4) if (max_v - min_v) > 0 else 0.01
            val = cols[i].number_input(feat, min_value=min_v, max_value=max_v,
                                       value=mean_v, step=step_v)
            input_vals.append(val)

    if st.button("🚀 Predict", use_container_width=True):
        inp_arr    = np.array([input_vals])
        inp_scaled = scaler.transform(inp_arr)

        if nb_type == "BernoulliNB":
            inp_scaled = (inp_scaled > 0).astype(int)
        elif nb_type == "ComplementNB":
            inp_scaled = np.abs(inp_scaled)

        prediction    = model.predict(inp_scaled)
        predicted_cls = le.inverse_transform(prediction)[0]
        proba         = model.predict_proba(inp_scaled)[0]

        # Color-coded result
        if len(target_classes) == 2 and str(predicted_cls) == str(target_classes[0]):
            st.error(f"### 🔴 Predicted Class: **{predicted_cls}**")
        else:
            st.success(f"### 🟢 Predicted Class: **{predicted_cls}**")

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Posterior Probabilities  P(C | X)")
            proba_df = pd.DataFrame({
                "Class":       [str(c) for c in target_classes],
                "Probability": proba
            })
            fig12, ax = plt.subplots(figsize=(5, 3))
            bars = ax.barh(proba_df["Class"], proba_df["Probability"],
                           color=COLORS[:len(target_classes)], edgecolor="white")
            ax.set_xlabel("Probability")
            ax.set_title("Posterior Probabilities")
            ax.set_xlim(0, 1)
            for i, v in enumerate(proba_df["Probability"]):
                ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=10)
            st.pyplot(fig12)

        with col_b:
            st.subheader("Bayes Calculation Summary")
            prior_prob = (df[target_col].astype(str) == str(predicted_cls)).mean()
            st.markdown(f"""
| Term | Value |
|------|-------|
| **Model Used** | `{nb_type}` |
| **Predicted Class** | `{predicted_cls}` |
| **Posterior  P(C\\|X)** | `{max(proba):.6f}` |
| **Prior  P(C)** | `{prior_prob:.6f}` |
| **Confidence** | `{max(proba)*100:.2f}%` |
| **Test Size** | `{test_size}` |
| **Var Smoothing** | `{var_smooth}` |
            """)

st.markdown("---")
st.markdown(
    "<center>Built with ❤️ using Streamlit & Scikit-learn | Naive Bayes Classifier Project</center>",
    unsafe_allow_html=True
)
