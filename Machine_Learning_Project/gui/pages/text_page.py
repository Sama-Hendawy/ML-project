"""Part C GUI tab: SMS spam / ham classification (loads saved models only)."""

import json
from pathlib import Path

import joblib
import streamlit as st

from text.preprocessing import clean_text

PROJECT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT / "models" / "text"


@st.cache_resource
def load_assets():
    required = [
        "tfidf_vectorizer.pkl",
        "logistic_regression.pkl",
        "linear_svm.pkl",
        "voting_ensemble.pkl",
        "model_info.json",
    ]
    missing = [name for name in required if not (MODEL_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved text model files in "
            f"{MODEL_DIR}: {', '.join(missing)}. Run the Part C notebooks to generate them."
        )
    return {
        "vectorizer": joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl"),
        "lr": joblib.load(MODEL_DIR / "logistic_regression.pkl"),
        "svm": joblib.load(MODEL_DIR / "linear_svm.pkl"),
        "voting": joblib.load(MODEL_DIR / "voting_ensemble.pkl"),
        "info": json.loads((MODEL_DIR / "model_info.json").read_text()),
    }


def render():
    st.header("Part C - SMS spam classification")
    st.caption("Clean text, transform with the saved TF-IDF vectorizer, predict with saved models.")
    try:
        assets = load_assets()
    except Exception as exc:
        st.error(f"Could not load text models: {exc}")
        return

    info = assets.get("info", {})
    acc = info.get("test_accuracy", {})
    if acc:
        st.caption("Saved test accuracy: " + " | ".join(f"{k}: {v:.2%}" for k, v in acc.items()))

    message = st.text_area("Type an SMS/email message", "Congratulations! You won a $1000 gift card. Claim now!")
    if st.button("Classify", type="primary"):
        try:
            cleaned = clean_text(message)
            X = assets["vectorizer"].transform([cleaned])
            labels = {0: "Ham", 1: "Spam"}

            lr_pred = int(assets["lr"].predict(X)[0])
            svm_pred = int(assets["svm"].predict(X)[0])
            vote_pred = int(assets["voting"].predict(X)[0])

            # LR probability gives a useful confidence signal.
            lr_proba = assets["lr"].predict_proba(X)[0]
            spam_prob = float(lr_proba[1])

            col1, col2, col3 = st.columns(3)
            col1.metric("Logistic Regression", labels[lr_pred], f"spam prob {spam_prob:.1%}")
            col2.metric("Linear SVM", labels[svm_pred])
            col3.metric("Voting ensemble", labels[vote_pred])

            # Linear SVM had the best test accuracy in this project.
            final = labels[svm_pred]
            if final == "Spam":
                st.error(f"Final prediction (Linear SVM): **{final}**")
            else:
                st.success(f"Final prediction (Linear SVM): **{final}**")

            st.caption("Cleaned text: " + (cleaned[:200] if cleaned else "(empty)"))
        except Exception as exc:
            st.error(f"Classification failed: {exc}")
    else:
        st.info("Type a message and press Classify.")


if __name__ == "__main__":
    render()
