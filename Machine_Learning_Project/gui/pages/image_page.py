"""Part B GUI tab: flower classification (loads saved models only)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
MODEL_DIRS = {
    "3 classes ENHANCED (recommended)": PROJECT / "models" / "images" / "enhanced_three",
    "5 classes ENHANCED": PROJECT / "models" / "images" / "enhanced_five",
    "3 classes (basic)": PROJECT / "models" / "images" / "three_classes",
    "5 classes (basic)": PROJECT / "models" / "images" / "basic",
}
AUTO_OPTION = "Auto-detect (compare all models)"


def _missing_files(model_dir, names):
    return [name for name in names if not (model_dir / name).exists()]


def _reference_accuracy(info):
    """Best saved test accuracy of a model set (dict for basic, float for enhanced)."""
    acc = info.get("test_accuracy")
    if isinstance(acc, dict):
        return max((float(v) for v in acc.values()), default=0.0)
    if isinstance(acc, (int, float)):
        return float(acc)
    return 0.0


@st.cache_resource
def load_assets(version):
    model_dir = MODEL_DIRS[version]
    info_path = model_dir / "model_info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"Missing model info: {info_path}. Run the image notebooks to generate saved models."
        )
    with open(info_path) as handle:
        info = json.load(handle)

    required = ["logistic_regression.pkl", "scaler.pkl", "model_info.json"]
    if info.get("enhanced"):
        required += ["linear_svm.pkl"]
    else:
        required += ["knn_classifier.pkl", "kmeans.pkl", "kmeans_mapping.json"]
    missing = _missing_files(model_dir, required)
    if missing:
        raise FileNotFoundError(
            "Missing saved model files in "
            f"{model_dir}: {', '.join(missing)}. "
            "Run the corresponding image notebook to generate them."
        )

    assets = {
        "logreg": joblib.load(model_dir / "logistic_regression.pkl"),
        "scaler": joblib.load(model_dir / "scaler.pkl"),
        "info": info,
    }

    if info.get("enhanced"):
        try:
            from images.feature_extraction import extract_features as enhanced_extract
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Enhanced image models need optional image dependencies "
                f"(missing: {exc.name}). Install requirements (e.g. opencv-python-headless, scikit-image)."
            ) from exc
        assets["svm"] = joblib.load(model_dir / "linear_svm.pkl")
        assets["extract"] = enhanced_extract
    else:
        try:
            from images.preprocessing import IMG_SIZE, extract_features as basic_extract
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Basic image models need optional image dependencies "
                f"(missing: {exc.name}). Install requirements (e.g. scikit-image)."
            ) from exc

        def _basic_extract(rgb):
            resized = np.asarray(
                Image.fromarray(rgb).resize(IMG_SIZE, Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
            return basic_extract(resized)

        assets["knn"] = joblib.load(model_dir / "knn_classifier.pkl")
        assets["kmeans"] = joblib.load(model_dir / "kmeans.pkl")
        with open(model_dir / "kmeans_mapping.json") as handle:
            assets["mapping"] = {int(k): int(v) for k, v in json.load(handle).items()}
        assets["extract"] = _basic_extract
    return assets


def render():
    st.header("Part B - Flower image classification")
    st.caption("All models and preprocessing objects are loaded from models/images/.")
    st.info(
        "The flower image dataset is not included in this repository. "
        "To train or regenerate image models, download it from "
        "https://www.kaggle.com/datasets/alxmamaev/flowers-recognition "
        "and extract it to data/images/raw/flowers/. You can still use saved models below."
    )

    available = [name for name, path in MODEL_DIRS.items() if (path / "model_info.json").exists()]
    if not available:
        st.warning(
            "No saved image model sets were found in models/images/. "
            "Run the image notebooks (01 -> 02 -> 03) after placing the dataset to generate them."
        )
        return

    version = st.selectbox("Model version", [AUTO_OPTION] + available)
    assets = None
    info = None
    classes = None
    enhanced = False
    if version != AUTO_OPTION:
        try:
            assets = load_assets(version)
        except Exception as exc:
            st.error(f"Could not load this image model set: {exc}")
            st.caption("Tip: basic/enhanced models need their image dependencies installed (see requirements.txt).")
            return

        info = assets["info"]
        classes = info["classes"]
        enhanced = bool(info.get("enhanced"))

        # Show saved accuracy so expectations are clear.
        acc = info.get("test_accuracy")
        if isinstance(acc, dict):
            acc_text = ", ".join(f"{k}: {v:.1%}" for k, v in acc.items())
        elif isinstance(acc, (int, float)):
            parts = [f"Logistic Regression: {float(acc):.1%}"]
            if "svm_test_accuracy" in info:
                parts.append(f"Linear SVM: {float(info['svm_test_accuracy']):.1%}")
            acc_text = ", ".join(parts)
        else:
            acc_text = None

        st.caption(
            f"Classes: {', '.join(classes)}. "
            + ("Enhanced features (HOG + HSV/LBP/foreground) + Linear SVM/LogReg." if enhanced else "Basic HOG + color-histogram features + LogReg/KNN/K-Means.")
        )
        if acc_text:
            st.caption(f"Saved test accuracy (reference): {acc_text}")
        st.caption("For best results, use a clear close-up photo of a flower that belongs to this model's classes.")
    else:
        st.caption(
            "Auto mode runs every saved model set and recommends the result from the set with "
            "the best saved test accuracy; LR confidence only breaks ties. Class sets differ "
            "between versions - check the 'class_set' column before using a prediction."
        )

    uploaded = st.file_uploader("Choose a flower image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a JPG or PNG image to see the predictions.")
        return
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=f"Uploaded image (original {image.size})", use_container_width=True)

    def _predict_one(version_name, assets_obj):
        info_obj = assets_obj["info"]
        classes_obj = info_obj["classes"]
        rgb_local = np.asarray(image, dtype=np.uint8)
        X_local = assets_obj["scaler"].transform(assets_obj["extract"](rgb_local).reshape(1, -1))
        proba_local = assets_obj["logreg"].predict_proba(X_local)[0]
        pred_lr_local = classes_obj[int(np.argmax(proba_local))]
        conf_local = float(np.max(proba_local))
        row = {
            "version": version_name,
            "class_set": ", ".join(classes_obj),
            "LR prediction": pred_lr_local,
            "LR confidence": conf_local,
        }
        # Saved test accuracy is the primary ranking signal; LR confidence only
        # breaks ties (the SVM has no calibrated probabilities).
        ranking = _reference_accuracy(info_obj) + 0.001 * conf_local
        if info_obj.get("enhanced"):
            pred_svm_local = classes_obj[int(assets_obj["svm"].predict(X_local)[0])]
            row["SVM prediction"] = pred_svm_local
            row["recommended"] = pred_svm_local
        else:
            pred_knn_local = classes_obj[int(assets_obj["knn"].predict(X_local)[0])]
            row["KNN prediction"] = pred_knn_local
            cluster = int(assets_obj["kmeans"].predict(X_local)[0])
            row["KMeans prediction"] = classes_obj[assets_obj["mapping"][cluster]]
            row["recommended"] = pred_knn_local
        row["_score"] = ranking
        return row, classes_obj, proba_local

    if st.button("Predict", type="primary"):
        try:
            if version == AUTO_OPTION:
                rows = []
                best = None
                for v in available:
                    a = load_assets(v)
                    row, cls_local, proba_local = _predict_one(v, a)
                    rows.append(row)
                    if best is None or row["_score"] > best["_score"]:
                        best = {"row": row, "_score": row["_score"],
                                "classes": cls_local, "proba": proba_local}
                if best is None:
                    st.error("No model could be loaded for prediction.")
                    return
                row = best["row"]
                st.success(
                    f"Auto prediction: **{row['recommended']}** (from {row['version']}, "
                    f"classes: {row['class_set']})"
                )
                rows.sort(key=lambda r: r["_score"], reverse=True)
                show = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]).copy()
                if "LR confidence" in show.columns:
                    show["LR confidence"] = show["LR confidence"].map(lambda x: f"{float(x):.1%}" if isinstance(x, (int, float)) else x)
                st.dataframe(show, use_container_width=True)
                st.write("Class probabilities (Logistic Regression, selected model):")
                prob_df = pd.DataFrame({"class": best["classes"], "probability": best["proba"]}).sort_values("probability", ascending=True)
                st.bar_chart(prob_df.set_index("class"), horizontal=True)
            else:
                row, _, proba = _predict_one(version, assets)
                pred_lr = row["LR prediction"]
                conf_lr = row["LR confidence"]

                col1, col2, col3 = st.columns(3)
                col1.metric("Logistic Regression", pred_lr, f"{conf_lr:.1%}")
                if enhanced:
                    pred_svm = row["SVM prediction"]
                    col2.metric("Linear SVM (recommended)", pred_svm)
                    agree = "agree" if pred_svm == pred_lr else "disagree"
                    col3.metric("Models", agree)
                    st.success(f"Prediction: **{pred_svm}** (SVM).  LR: **{pred_lr}** ({conf_lr:.1%})")
                else:
                    pred_knn = row["KNN prediction"]
                    col2.metric("KNN (recommended)", pred_knn)
                    col3.metric("K-Means", row["KMeans prediction"])
                    st.success(f"Prediction: **{pred_knn}** (KNN).  LR: **{pred_lr}** ({conf_lr:.1%})")

                st.write("Class probabilities (Logistic Regression):")
                prob_df = pd.DataFrame({"class": classes, "probability": proba}).sort_values("probability", ascending=True)
                st.bar_chart(prob_df.set_index("class"), horizontal=True)
                st.caption("Important: a model can only predict its own classes. If your flower is not in this model's class list, switch model version.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    with st.expander("Compare all available model versions"):
        st.caption("Useful when you're not sure which class set matches the image. The 3-class ENHANCED model is usually the most accurate for dandelion/sunflower/tulip.")
        if st.button("Run comparison"):
            rows = []
            for v in available:
                try:
                    a = load_assets(v)
                    row, _, _ = _predict_one(v, a)
                    row["LR confidence"] = f"{row['LR confidence']:.1%}"
                    rows.append(row)
                except Exception as e:
                    rows.append({"version": v, "error": str(e)})
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    render()
