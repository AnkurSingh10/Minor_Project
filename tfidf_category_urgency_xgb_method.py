import argparse
import re

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

# ------------------------------------------------------------------------
# CHANGES IN THIS VERSION, based on feature_importance_check.py run on the
# real training data:
#
#   - make_text() no longer folds channel/district/complaint_history into
#     the TF-IDF text blob. channel and district showed no statistically
#     significant association with category OR urgency (Cramer's V ~0.03-
#     0.07, p-values 0.06-0.89) and district net-hurt urgency CV by -0.0064.
#     They're dropped entirely, not even one-hot encoded.
#
#   - complaint_history IS kept, as a one-hot feature appended to the
#     urgency model only (not category -- p=0.37 there, no association).
#     It was the one real signal: Cramer's V=0.235, p<0.0001 vs urgency,
#     +0.0099 macro-F1 in ablation, ranked in the top 3% of ~18,900
#     features by |coefficient|.
#
#   - category_oof_probs / category_probs_test stacking into the urgency
#     model is REMOVED. pd.crosstab(category, urgency, normalize="index")
#     on the real data showed urgency rates flat across all 8 categories
#     (critical 0.17-0.19, high 0.32-0.41, routine 0.40-0.51) -- category
#     carries ~no information about urgency, so feeding it in was adding
#     dimensions without signal. If you want to re-verify this on your
#     current data before trusting it, add --cv and compare macro-F1 with
#     the category feature added back in (git-diff style, keep whichever
#     wins).
#
#   - category CV macro-F1 was a perfect 1.0000 (std 0.0000) with text
#     alone -- there is no headroom left there. Effort is better spent on
#     urgency, which is clearly where real separation between candidates
#     will happen (matches the brief's framing that urgency is the hard,
#     deliberately-decorrelated part).
# ------------------------------------------------------------------------


def normalize_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = s.replace("\n", " ")
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def make_text(row):
    subject = normalize_text(row.get("subject", ""))
    body = normalize_text(row.get("body", ""))
    return f"{subject} . {body}".strip()


def build_category_pipeline():
    text_features = FeatureUnion([
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                strip_accents="unicode",
                sublinear_tf=True,
                max_features=30000,
            ),
        ),
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                strip_accents="unicode",
                sublinear_tf=True,
                max_features=20000,
            ),
        ),
    ])

    model = LogisticRegression(
        max_iter=3000,
        solver="saga",
        class_weight="balanced",
        C=3.0,
    )

    return Pipeline([
        ("text", text_features),
        ("selector", SelectKBest(chi2, k=15000)),
        ("model", model),
    ])


def build_urgency_text_vectorizer():
    """Separate instance from the category pipeline's internal vectorizer --
    urgency gets its own fit so vocabulary isn't shared/contaminated across
    the two targets."""
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  strip_accents="unicode", sublinear_tf=True, max_features=30000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                  strip_accents="unicode", sublinear_tf=True, max_features=20000)),
    ])


def make_urgency_model():
    """Factory so cv/local_val/final fit each get a fresh, unfitted model —
    never reuse a fitted XGBClassifier across evaluation contexts."""
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="multi:softmax",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )


def split_label(label):
    if pd.isna(label):
        return "", ""
    category, urgency = str(label).split("|", 1)
    return category, urgency


def combine_labels(categories, urgencies):
    return [f"{cat}|{urg}" for cat, urg in zip(categories, urgencies)]


def build_urgency_features(text_series, history_series, urg_vectorizer, history_encoder,
                            selector=None, fit=False, y=None, k=15000):
    """Builds [char+word TF-IDF | complaint_history one-hot], optionally
    fitting the vectorizer/encoder/selector (train) or just transforming
    (val/test)."""
    if fit:
        X_text = urg_vectorizer.fit_transform(text_series)
        X_hist = history_encoder.fit_transform(history_series.to_frame())
    else:
        X_text = urg_vectorizer.transform(text_series)
        X_hist = history_encoder.transform(history_series.to_frame())

    X_full = hstack([X_text, csr_matrix(X_hist)]).tocsr()

    if selector is not None:
        if fit:
            X_full = selector.fit_transform(X_full, y)
        else:
            X_full = selector.transform(X_full)

    return X_full


def train_and_predict(train_path: str, test_path: str, submission_path: str, cv: bool = False, local_val: bool = False, val_size: float = 0.2):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if "label" not in train_df.columns:
        raise ValueError("Training data must contain a 'label' column.")
    if "label" in test_df.columns:
        raise ValueError("Test data should not contain a 'label' column for Kaggle submission; the hidden labels are withheld.")

    train_df["text"] = train_df.apply(make_text, axis=1)
    test_df["text"] = test_df.apply(make_text, axis=1)
    train_df["complaint_history"] = train_df["complaint_history"].fillna("unknown").astype(str)
    test_df["complaint_history"] = test_df["complaint_history"].fillna("unknown").astype(str)

    train_df[["category", "urgency"]] = train_df["label"].apply(lambda x: pd.Series(split_label(x)))

    X_train_text = train_df["text"]
    y_category = train_df["category"]
    y_urgency = train_df["urgency"]
    X_test_text = test_df["text"]

    urgency_encoder = LabelEncoder()
    y_urgency_encoded = urgency_encoder.fit_transform(y_urgency)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # --cv : honest per-fold evaluation of category + urgency, each
    # trained/evaluated independently (no cross-target stacking, per the
    # crosstab finding that category carries ~no urgency signal).
    # ------------------------------------------------------------------
    if cv:
        cat_model_for_report = build_category_pipeline()
        cat_preds_report = cross_val_predict(cat_model_for_report, X_train_text, y_category, cv=skf, method="predict", n_jobs=1)
        cat_f1 = f1_score(y_category, cat_preds_report, average="macro")
        print(f"Category CV macro F1: {cat_f1:.4f}")
        print(classification_report(y_category, cat_preds_report, digits=4))

        fold_accs, fold_f1s = [], []
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train_text, y_category)):
            X_tr_text, X_va_text = X_train_text.iloc[tr_idx], X_train_text.iloc[va_idx]
            hist_tr, hist_va = train_df["complaint_history"].iloc[tr_idx], train_df["complaint_history"].iloc[va_idx]
            y_cat_tr, y_cat_va = y_category.iloc[tr_idx], y_category.iloc[va_idx]
            y_urg_tr_enc, y_urg_va_enc = y_urgency_encoded[tr_idx], y_urgency_encoded[va_idx]
            y_urg_va = y_urgency.iloc[va_idx]

            cat_fold_model = build_category_pipeline()
            cat_fold_model.fit(X_tr_text, y_cat_tr)
            cat_va_pred = cat_fold_model.predict(X_va_text)

            urg_vec = build_urgency_text_vectorizer()
            history_enc = OneHotEncoder(handle_unknown="ignore")
            selector = SelectKBest(chi2, k=15000)

            X_urg_tr = build_urgency_features(X_tr_text, hist_tr, urg_vec, history_enc,
                                               selector=selector, fit=True, y=y_urg_tr_enc)
            X_urg_va = build_urgency_features(X_va_text, hist_va, urg_vec, history_enc, selector=selector)

            urg_fold_model = make_urgency_model()
            urg_fold_model.fit(X_urg_tr, y_urg_tr_enc)
            urg_va_pred_enc = urg_fold_model.predict(X_urg_va)
            urg_va_pred = urgency_encoder.inverse_transform(urg_va_pred_enc)

            combined_true = combine_labels(y_cat_va.tolist(), y_urg_va.tolist())
            combined_pred = combine_labels(cat_va_pred, urg_va_pred)
            fold_acc = accuracy_score(combined_true, combined_pred)
            fold_f1 = f1_score(combined_true, combined_pred, average="macro")
            fold_accs.append(fold_acc)
            fold_f1s.append(fold_f1)
            print(f"[cv fold {fold_idx}] combined acc={fold_acc:.4f} macroF1={fold_f1:.4f}")

        print(f"\nCombined label CV accuracy (honest, 5-fold mean): {sum(fold_accs) / len(fold_accs):.4f}")
        print(f"Combined label CV macro F1 (honest, 5-fold mean): {sum(fold_f1s) / len(fold_f1s):.4f}")


    if local_val:
        train_idx, val_idx = train_test_split(
            train_df.index, test_size=val_size, random_state=42, stratify=y_category
        )
        X_tr, X_val = X_train_text.loc[train_idx], X_train_text.loc[val_idx]
        hist_tr, hist_val = train_df["complaint_history"].loc[train_idx], train_df["complaint_history"].loc[val_idx]
        y_cat_tr, y_cat_val = y_category.loc[train_idx], y_category.loc[val_idx]
        y_urg_val_true = y_urgency.loc[val_idx]

        cat_local_model = build_category_pipeline()
        cat_local_model.fit(X_tr, y_cat_tr)
        cat_val_pred = cat_local_model.predict(X_val)
        print(f"Category local accuracy: {accuracy_score(y_cat_val, cat_val_pred):.4f}")
        print(f"Category local macro F1: {f1_score(y_cat_val, cat_val_pred, average='macro'):.4f}")

        urg_vec = build_urgency_text_vectorizer()
        history_enc = OneHotEncoder(handle_unknown="ignore")
        selector = SelectKBest(chi2, k=15000)

        y_urg_tr_enc = urgency_encoder.transform(y_urgency.loc[train_idx])
        y_urg_val_enc = urgency_encoder.transform(y_urg_val_true)

        X_urg_tr = build_urgency_features(X_tr, hist_tr, urg_vec, history_enc,
                                           selector=selector, fit=True, y=y_urg_tr_enc)
        X_urg_val = build_urgency_features(X_val, hist_val, urg_vec, history_enc, selector=selector)

        urgency_local_model = make_urgency_model()
        urgency_local_model.fit(X_urg_tr, y_urg_tr_enc)
        urg_val_pred_enc = urgency_local_model.predict(X_urg_val)
        urg_val_pred = urgency_encoder.inverse_transform(urg_val_pred_enc)

        print(f"Urgency local accuracy: {accuracy_score(y_urg_val_true, urg_val_pred):.4f}")
        print(f"Urgency local macro F1: {f1_score(y_urg_val_enc, urg_val_pred_enc, average='macro'):.4f}")

        combined_val_pred = combine_labels(cat_val_pred, urg_val_pred)
        combined_val_true = combine_labels(y_cat_val.tolist(), y_urg_val_true.tolist())
        print(f"Combined label local accuracy: {accuracy_score(combined_val_true, combined_val_pred):.4f}")
        print(f"Combined label local macro F1: {f1_score(combined_val_true, combined_val_pred, average='macro'):.4f}")


    category_model = build_category_pipeline()
    category_model.fit(X_train_text, y_category)
    category_pred = category_model.predict(X_test_text)

    urg_vec = build_urgency_text_vectorizer()
    history_enc = OneHotEncoder(handle_unknown="ignore")
    selector = SelectKBest(chi2, k=15000)

    X_urg_train = build_urgency_features(X_train_text, train_df["complaint_history"], urg_vec, history_enc,
                                          selector=selector, fit=True, y=y_urgency_encoded)
    X_urg_test = build_urgency_features(X_test_text, test_df["complaint_history"], urg_vec, history_enc, selector=selector)

    urgency_model = make_urgency_model()
    urgency_model.fit(X_urg_train, y_urgency_encoded)
    urgency_pred_encoded = urgency_model.predict(X_urg_test)
    urgency_pred = urgency_encoder.inverse_transform(urgency_pred_encoded)

    final_labels = combine_labels(category_pred, urgency_pred)

    submission = pd.DataFrame({"id": test_df["id"], "label": final_labels})
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    print(submission.head())


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Train category and urgency models separately, then recombine the final labels.")
#     parser.add_argument("--train", type=str, default="train.csv")
#     parser.add_argument("--test", type=str, default="test.csv")
#     parser.add_argument("--out", type=str, default="submission.csv")
#     parser.add_argument("--cv", action="store_true", help="Run 5-fold cross-validation on the category and urgency models.")
#     parser.add_argument("--local-val", action="store_true", help="Also run a train/validation split and print local accuracy/F1.")
#     parser.add_argument("--val-size", type=float, default=0.2, help="Validation split fraction when --local-val is used.")
#     args, _ = parser.parse_known_args()

#     train_and_predict(args.train, args.test, args.out, cv=args.cv, local_val=args.local_val, val_size=args.val_size)
train_and_predict("/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/train.csv", "/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv", "submission.csv", cv=False, local_val=True)