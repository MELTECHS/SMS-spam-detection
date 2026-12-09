"""
train_model.py
--------------
Trains and evaluates SMS spam classifiers:
    1. Load and explore the SMS Spam Collection dataset
    2. Clean and preprocess the text
    3. Convert text to numbers with TF-IDF
    4. Train Naive Bayes, Logistic Regression and SVM
    5. Compare them (accuracy, precision, recall, F1, confusion matrix)
    6. Analyse false positives and false negatives
    7. Save the best model and the vectorizer for the Streamlit app

Run with:  python train_model.py
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from text_preprocessing import preprocess_text

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "spam.csv")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.2

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Load and explore the data
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load the Kaggle spam.csv file and keep only the two useful columns."""
    df = pd.read_csv(path, encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic information and save two exploratory charts."""
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"\nClass distribution:\n{df['label'].value_counts()}")
    print(f"\nClass percentages:\n{df['label'].value_counts(normalize=True).round(3) * 100}")

    # Chart 1: class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="label", palette=["#4c72b0", "#c44e52"])
    plt.title("Distribution of Ham vs Spam Messages")
    plt.xlabel("Message type")
    plt.ylabel("Number of messages")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # Chart 2: message length by class
    lengths = df.assign(length=df["message"].str.len())
    plt.figure(figsize=(8, 4))
    sns.histplot(data=lengths, x="length", hue="label", bins=50, kde=True,
                 palette={"ham": "#4c72b0", "spam": "#c44e52"})
    plt.title("Message Length by Class")
    plt.xlabel("Number of characters")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "message_length.png"), dpi=150)
    plt.close()

    print("\nAverage message length (characters):")
    print(lengths.groupby("label")["length"].mean().round(1))


# ---------------------------------------------------------------------------
# 2. Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test) -> dict:
    """Return a dictionary of metrics for one trained model."""
    y_pred = model.predict(X_test)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
    }


def plot_confusion_matrices(models, X_test, y_test) -> None:
    """Save a side-by-side confusion matrix for every model."""
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    for ax, (name, model) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()


def plot_model_comparison(results: pd.DataFrame) -> None:
    """Save a grouped bar chart comparing the four metrics for each model."""
    melted = results.melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model")
    plt.ylim(0.8, 1.01)
    plt.title("Model Performance Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def plot_top_words(model, vectorizer, top_n: int = 15) -> None:
    """Save the words that push Logistic Regression most towards spam or ham."""
    words = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    top_spam = np.argsort(coefs)[-top_n:]
    top_ham = np.argsort(coefs)[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(words[top_spam], coefs[top_spam], color="#c44e52")
    axes[0].set_title(f"Top {top_n} words indicating SPAM")
    axes[1].barh(words[top_ham], coefs[top_ham], color="#4c72b0")
    axes[1].set_title(f"Top {top_n} words indicating HAM")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_words.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 3. Main training pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    # --- Load and explore ---
    df = load_data(DATA_PATH)
    explore_data(df)

    # --- Clean ---
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\nRows after removing duplicates: {len(df)}")

    df["clean_message"] = df["message"].apply(preprocess_text)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    print("\nExample of preprocessing:")
    for i in range(3):
        print(f"  Original: {df['message'][i][:80]}")
        print(f"  Cleaned : {df['clean_message'][i][:80]}\n")

    # --- Split (stratified so both sets keep the same spam ratio) ---
    X_train_text, X_test_text, y_train, y_test, idx_train, idx_test = train_test_split(
        df["clean_message"],
        df["target"],
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )
    print(f"Training samples: {len(X_train_text)} | Testing samples: {len(X_test_text)}")

    # --- TF-IDF ---
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"TF-IDF feature matrix: {X_train.shape}")

    # --- Train the three classifiers ---
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10,
                                                  class_weight="balanced",
                                                  random_state=RANDOM_STATE),
        "SVM": LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate_model(name, model, X_test, y_test))

    results_df = pd.DataFrame(results).set_index("Model").round(4).reset_index()
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)

    # --- Charts ---
    plot_confusion_matrices(models, X_test, y_test)
    plot_model_comparison(results_df)
    plot_top_words(models["Logistic Regression"], vectorizer)

    # --- Pick the best model by F1-score (best balance of precision and recall) ---
    best_name = results_df.sort_values("F1-Score", ascending=False).iloc[0]["Model"]
    best_model = models[best_name]
    print(f"\nBest model (highest F1-score): {best_name}")

    y_pred = best_model.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    # --- False positive / false negative analysis ---
    test_df = df.loc[idx_test].copy()
    test_df["predicted"] = y_pred
    false_positives = test_df[(test_df["target"] == 0) & (test_df["predicted"] == 1)]
    false_negatives = test_df[(test_df["target"] == 1) & (test_df["predicted"] == 0)]

    print("=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)
    print(f"False positives (legitimate messages flagged as spam): {len(false_positives)}")
    print(f"False negatives (spam that slipped through): {len(false_negatives)}")

    false_positives[["message"]].to_csv(os.path.join(OUTPUT_DIR, "false_positives.csv"), index=False)
    false_negatives[["message"]].to_csv(os.path.join(OUTPUT_DIR, "false_negatives.csv"), index=False)

    print("\nSample false positives:")
    for msg in false_positives["message"].head(5):
        print(f"  - {msg[:100]}")
    print("\nSample false negatives:")
    for msg in false_negatives["message"].head(5):
        print(f"  - {msg[:100]}")

    # --- Save artefacts for the Streamlit app ---
    joblib.dump(best_model, os.path.join(MODEL_DIR, "spam_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump({"best_model": best_name}, os.path.join(MODEL_DIR, "model_info.pkl"))
    print(f"\nSaved model and vectorizer to '{MODEL_DIR}/'")


if __name__ == "__main__":
    main()
