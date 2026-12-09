# SMS Spam Detection System

An intelligent application that classifies SMS text messages as **spam** or **ham** (legitimate) using Natural Language Processing and Machine Learning, with a Streamlit web interface.

**Live app:** https://sms-spam-detector-pshzquq6vhegtru5sapxpz.streamlit.app/

## Project Overview
The system cleans raw text messages, converts them into numerical features with TF-IDF, and trains three classifiers (Naive Bayes, Logistic Regression and SVM). The best model, chosen by F1-score, is used by a Streamlit app where users can type a message and get an instant classification.

## Dataset
[SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset): 5,572 labelled messages (4,825 ham, 747 spam). After removing 403 duplicates, 5,169 unique messages were used.

## Project Structure
```
spam_detection/
├── data/spam.csv              # dataset
├── models/                    # saved model, vectorizer
├── outputs/                   # charts, results, error analysis
├── text_preprocessing.py      # text cleaning (shared by training and app)
├── train_model.py             # training and evaluation
├── app.py                     # Streamlit interface
├── requirements.txt
└── README.md
```

## Methodology
1. **Exploration:** class balance (about 87% ham, 13% spam), message length (spam is roughly twice as long on average), missing values and duplicates.
2. **Preprocessing:** lowercasing; replacing links, numbers and currency symbols with placeholder tokens; removing punctuation; tokenization; stopword removal; Porter stemming.
3. **Feature extraction:** TF-IDF with unigrams and bigrams (up to 5,000 features).
4. **Split:** 80% train / 20% test, stratified to keep the spam ratio.
5. **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM.
6. **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix.
7. **Error analysis:** false positives and false negatives saved to `outputs/`.

## Results
| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Naive Bayes (selected)** | **0.9874** | **0.9609** | 0.9389 | **0.9498** |
| Logistic Regression | 0.9807 | 0.9111 | 0.9389 | 0.9248 |
| SVM | 0.9865 | 0.9466 | 0.9466 | 0.9466 |

Naive Bayes achieved the highest F1-score and was selected as the final model. On the 1,034 test messages it produced 5 false positives and 8 false negatives.

## Error Analysis
-## Error Analysis
The best model made 5 false positives and 8 false negatives on the test set.

**False positives** (legitimate messages flagged as spam) were mostly short, informal
messages containing features that are common in spam, such as prices and currency
symbols, numbers, and words like "congratulation" or "deal".

**False negatives** (spam that slipped through) fell into three groups:
- Promotions, quizzes and event notices written in a normal conversational tone
  (e.g. Burger King offer, Simpsons quiz, club ticket announcement)
- Very short messages with little text to analyse (e.g. a ringtone code)
- Messages with slang, misspellings or scrambled text (e.g. obfuscated adult content)

TF-IDF only looks at which words appear, not their meaning or context, so spam that avoids
typical spam keywords is difficult to catch.

## Limitations
- The dataset is old and region-specific, so newer scam styles may be missed.
- Spam is only about 13% of the data, so the model sees fewer spam examples.
- TF-IDF ignores word order and deeper meaning. A neural model such as an LSTM could capture more context.

## Future Improvements
- Add an LSTM model for comparison.
- Train on a larger and more recent dataset.
- Tune hyperparameters with cross-validation.

## How to Run
```bash
pip install -r requirements.txt
python train_model.py       # trains models, saves charts and results
streamlit run app.py        # launches the web app
```

## Technologies
Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn, Streamlit
