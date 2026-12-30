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
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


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
    channel = normalize_text(row.get("channel", ""))
    district = normalize_text(row.get("district", ""))
    complaint_history = normalize_text(row.get("complaint_history", ""))
    return " ".join([subject, body, channel, district, complaint_history]).strip()


def build_pipeline():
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
        multi_class="auto",
    )

    pipe = Pipeline([
        ("text", text_features),
        ("selector", SelectKBest(chi2, k=15000)),
        ("model", model),
    ])
    return pipe


def make_urgency_model():
    """Factory so cv/local_val/final fit each get a fresh, unfitted model —
    never reuse a fitted XGBClassifier across evaluation contexts."""
    # return XGBClassifier(
    #     n_estimators=400,
    #     max_depth=6,
    #     learning_rate=0.05,
    #     subsample=0.9,
    #     colsample_bytree=0.9,
    #     reg_lambda=1.0,
    #     objective="multi:softmax",
    #     eval_metric="mlogloss",
    #     random_state=42,
    #     n_jobs=-1,
    # )
    return  LogisticRegression(max_iter=500)


def split_label(label):
    if pd.isna(label):
        return "", ""
    category, urgency = str(label).split("|", 1)
    return category, urgency


def combine_labels(categories, urgencies):
    return [f"{cat}|{urg}" for cat, urg in zip(categories, urgencies)]


def train_and_predict(train_path: str, test_path: str, submission_path: str, cv: bool = False, local_val: bool = False, val_size: float = 0.2):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if "label" not in train_df.columns:
        raise ValueError("Training data must contain a 'label' column.")
    if "label" in test_df.columns:
        raise ValueError("Test data should not contain a 'label' column for Kaggle submission; the hidden labels are withheld.")

    train_df["text"] = train_df.apply(make_text, axis=1)
    test_df["text"] = test_df.apply(make_text, axis=1)

    train_df[["category", "urgency"]] = train_df["label"].apply(lambda x: pd.Series(split_label(x)))

    X_train = train_df["text"]
    y_category = train_df["category"]
    y_urgency = train_df["urgency"]
    X_test = test_df["text"]

    urgency_encoder = LabelEncoder()
    y_urgency_encoded = urgency_encoder.fit_transform(y_urgency)

    text_vectorizer = FeatureUnion([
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

    X_text_train = text_vectorizer.fit_transform(X_train)
    X_text_test = text_vectorizer.transform(X_test)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # --cv : honest per-fold evaluation of the FULL stacked pipeline.
    #
    # Fix vs. the original: the old code fit urgency_model once on ALL
    # training rows, then called .predict() on those SAME rows and
    # reported that as the "CV" score. That measures memorization, not
    # generalization. Below, each fold fits both the category model and
    # the urgency stacker on the fold's train split ONLY, and evaluates
    # on the fold's held-out split — the metric you should actually
    # trust before submitting.
    # ------------------------------------------------------------------
    if cv:
        cat_model_for_report = build_pipeline()
        cat_preds_report = cross_val_predict(cat_model_for_report, X_train, y_category, cv=skf, method="predict", n_jobs=1)
        cat_f1 = f1_score(y_category, cat_preds_report, average="macro")
        print(f"Category CV macro F1: {cat_f1:.4f}")
        print(classification_report(y_category, cat_preds_report, digits=4))

        fold_accs, fold_f1s = [], []
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_category)):
            X_tr_text, X_va_text = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_cat_tr, y_cat_va = y_category.iloc[tr_idx], y_category.iloc[va_idx]
            y_urg_tr = y_urgency.iloc[tr_idx]
            y_urg_va = y_urgency.iloc[va_idx]

            cat_fold_model = build_pipeline()
            cat_fold_model.fit(X_tr_text, y_cat_tr)
            cat_va_pred = cat_fold_model.predict(X_va_text)

            # Category probs used to TRAIN the urgency stacker are in-sample
            # (same rows the category model just fit on) -- fine as a
            # training feature. What matters for an honest score is that
            # evaluation below uses only out-of-fold predictions.
            cat_tr_probs = cat_fold_model.predict_proba(X_tr_text)
            cat_va_probs = cat_fold_model.predict_proba(X_va_text)  # genuinely held-out

            X_urg_text_tr = text_vectorizer.transform(X_tr_text)
            X_urg_text_va = text_vectorizer.transform(X_va_text)

            y_urg_tr_enc = urgency_encoder.transform(y_urg_tr)
            y_urg_va_enc = urgency_encoder.transform(y_urg_va)

            urg_fold_model = make_urgency_model()
            urg_fold_model.fit(hstack([X_urg_text_tr, csr_matrix(cat_tr_probs)]).tocsr(), y_urg_tr_enc)
            urg_va_pred_enc = urg_fold_model.predict(hstack([X_urg_text_va, csr_matrix(cat_va_probs)]).tocsr())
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

    # ------------------------------------------------------------------
    # --local-val : single held-out split. This part of the original
    # script's REPORTED metric was already honest (val predictions used
    # only out-of-fold category probs). Cleaned up here: reuses the
    # already-fitted text_vectorizer via row slicing instead of
    # confusingly refitting it under the name "X_val_text" (which
    # actually held train-set features, not val).
    # ------------------------------------------------------------------
    if local_val:
        train_idx, val_idx = train_test_split(
            train_df.index, test_size=val_size, random_state=42, stratify=y_category
        )
        X_tr, X_val = X_train.loc[train_idx], X_train.loc[val_idx]
        y_cat_tr, y_cat_val = y_category.loc[train_idx], y_category.loc[val_idx]

        cat_local_model = build_pipeline()
        cat_local_model.fit(X_tr, y_cat_tr)
        cat_val_pred = cat_local_model.predict(X_val)
        print(f"Category local accuracy: {accuracy_score(y_cat_val, cat_val_pred):.4f}")
        print(f"Category local macro F1: {f1_score(y_cat_val, cat_val_pred, average='macro'):.4f}")

        # slice the ALREADY-fitted global text_vectorizer's output instead
        # of refitting it -- avoids vocabulary drift and the misleading
        # "X_val_text" name from the original script.
        X_tr_text = X_text_train[train_df.index.get_indexer(train_idx)]
        X_val_text = X_text_train[train_df.index.get_indexer(val_idx)]

        cat_tr_probs = cat_local_model.predict_proba(X_tr)   # in-sample, used only as training feature
        cat_val_probs = cat_local_model.predict_proba(X_val)  # genuinely held-out

        local_urg_train_encoded = urgency_encoder.transform(y_urgency.loc[train_idx])
        local_urg_val_true_encoded = urgency_encoder.transform(y_urgency.loc[val_idx])

        urgency_local_model = make_urgency_model()
        urgency_local_model.fit(hstack([X_tr_text, csr_matrix(cat_tr_probs)]).tocsr(), local_urg_train_encoded)
        urg_val_pred_encoded = urgency_local_model.predict(hstack([X_val_text, csr_matrix(cat_val_probs)]).tocsr())
        urg_val_pred = urgency_encoder.inverse_transform(urg_val_pred_encoded)
        val_urg_true = y_urgency.loc[val_idx]

        print(f"Urgency local accuracy (stacked): {accuracy_score(val_urg_true, urg_val_pred):.4f}")
        print(f"Urgency local macro F1 (stacked): {f1_score(local_urg_val_true_encoded, urg_val_pred_encoded, average='macro'):.4f}")

        combined_val_pred = combine_labels(cat_val_pred, urg_val_pred)
        combined_val_true = combine_labels(y_cat_val.tolist(), val_urg_true.tolist())
        print(f"Combined label local accuracy (stacked): {accuracy_score(combined_val_true, combined_val_pred):.4f}")
        print(f"Combined label local macro F1 (stacked): {f1_score(combined_val_true, combined_val_pred, average='macro'):.4f}")

    # ------------------------------------------------------------------
    # FINAL FIT for submission.
    #
    # Fix vs. the original: category_probs_train used to be
    # category_model.predict_proba(X_train) -- IN-SAMPLE, computed by a
    # model that had already been fit on X_train, so those probabilities
    # are near-one-hot and much more confident than what category_model
    # will produce on genuinely unseen test rows. Training urgency_model
    # on that overconfident signal, then feeding it honest (less
    # confident) probabilities at test time, is a train/test mismatch.
    # Below, cross_val_predict generates honest out-of-fold category
    # probabilities for every training row before the urgency model
    # ever sees them.
    # ------------------------------------------------------------------
    category_model = build_pipeline()
    category_oof_probs = cross_val_predict(
        category_model, X_train, y_category, cv=skf, method="predict_proba", n_jobs=1
    )

    category_model.fit(X_train, y_category)  # refit on all of train, for use at test time
    category_probs_test = category_model.predict_proba(X_test)
    category_pred = category_model.predict(X_test)

    urgency_model = make_urgency_model()
    urgency_model.fit(hstack([X_text_train, csr_matrix(category_oof_probs)]).tocsr(), y_urgency_encoded)
    urgency_pred_encoded = urgency_model.predict(hstack([X_text_test, csr_matrix(category_probs_test)]).tocsr())
    urgency_pred = urgency_encoder.inverse_transform(urgency_pred_encoded)

    final_labels = combine_labels(category_pred, urgency_pred)

    submission = pd.DataFrame({"id": test_df["id"], "label": final_labels})
    submission.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    print(submission.head())


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Train category and urgency models separately, then recombine the final labels.")
#     parser.add_argument("--train", type=str, default="/kaggle/input/datasets/ankursingh0110/new-train/train.csv")
#     parser.add_argument("--test", type=str, default="/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv")
#     parser.add_argument("--out", type=str, default="submission.csv")
#     parser.add_argument("--cv", action="store_true", help="Run 5-fold cross-validation on the category and urgency models.")
#     parser.add_argument("--local-val", action="store_true", help="Also run a train/validation split and print local accuracy/F1.")
#     parser.add_argument("--val-size", type=float, default=0.2, help="Validation split fraction when --local-val is used.")
#     args, _ = parser.parse_known_args()

    # calling the function directly in a notebook cell
train_and_predict("/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/train.csv", "/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv", "submission.csv", cv=True, local_val=True)