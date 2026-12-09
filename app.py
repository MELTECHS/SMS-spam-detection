"""
app.py
------
Streamlit interface for the SMS Spam Detection System.
Users type or paste a message and the trained model classifies it as spam or ham.

Run with:  streamlit run app.py
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from text_preprocessing import preprocess_text

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

SAMPLE_MESSAGES = {
    "Spam example": "WINNER!! You have been selected to receive a £900 prize reward. "
                    "Call 09061701461 now to claim. Claim code KL341. Valid 12 hours only.",
    "Ham example": "Hey, are we still meeting at the library at 4pm? Let me know if you are running late.",
}


# ---------------------------------------------------------------------------
# Load the saved model (cached so it is only loaded once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "spam_model.pkl"))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    info = joblib.load(os.path.join(MODEL_DIR, "model_info.pkl"))
    return model, vectorizer, info


def predict_message(message, model, vectorizer):
    """Return (is_spam, spam_probability) for a single message."""
    cleaned = preprocess_text(message)
    features = vectorizer.transform([cleaned])
    is_spam = int(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        spam_prob = float(model.predict_proba(features)[0][1])
    else:
        # LinearSVC has no probabilities, so convert its decision score with a sigmoid
        score = float(model.decision_function(features)[0])
        spam_prob = float(1 / (1 + np.exp(-score)))
    return is_spam, spam_prob, cleaned


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
st.title("📩 SMS Spam Detection System")
st.write("Enter a text message below and the model will tell you whether it is "
         "**spam** or a legitimate message (**ham**).")

try:
    model, vectorizer, info = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first to train the model.")
    st.stop()

tab_predict, tab_performance, tab_about = st.tabs(["Classify a message", "Model performance", "About"])

# ---- Tab 1: prediction ----
with tab_predict:
    st.caption(f"Active model: **{info['best_model']}**")

    choice = st.selectbox("Try a sample message (optional)", ["-- type my own --"] + list(SAMPLE_MESSAGES))
    default_text = SAMPLE_MESSAGES.get(choice, "")
    message = st.text_area("Message", value=default_text, height=150,
                           placeholder="Type or paste an SMS message here...")

    if st.button("Classify message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            is_spam, spam_prob, cleaned = predict_message(message, model, vectorizer)
            if is_spam:
                st.error("🚨 This message looks like **SPAM**")
            else:
                st.success("✅ This message looks **legitimate (HAM)**")

            st.progress(min(max(spam_prob, 0.0), 1.0), text=f"Spam score: {spam_prob * 100:.1f}%")

            with st.expander("See how the message was processed"):
                st.write("**Cleaned text passed to the model:**")
                st.code(cleaned if cleaned else "(nothing left after cleaning)")

# ---- Tab 2: model performance ----
with tab_performance:
    results_path = os.path.join(OUTPUT_DIR, "model_results.csv")
    if os.path.exists(results_path):
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(results_path), hide_index=True)

        for title, filename in [("Performance chart", "model_comparison.png"),
                                ("Confusion matrices", "confusion_matrices.png"),
                                ("Most influential words", "top_words.png")]:
            path = os.path.join(OUTPUT_DIR, filename)
            if os.path.exists(path):
                st.subheader(title)
                st.image(path)
    else:
        st.info("Run `python train_model.py` to generate the performance report.")

# ---- Tab 3: about ----
with tab_about:
    st.markdown("""
**How it works**
1. The message is cleaned: lowercased, links/numbers/currency replaced, punctuation and stopwords removed, words stemmed.
2. The cleaned text is converted to numbers using **TF-IDF**.
3. A trained machine learning classifier predicts spam or ham.

**Dataset:** SMS Spam Collection (5,572 labelled messages).

**Limitations:** the dataset is older and mostly British/Singaporean English, so the model
may miss newer scam styles and can misjudge slang or short messages.
""")
