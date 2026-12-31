# Amazon Review Sentiment Analysis

Predicts whether a product review is positive or negative, with a Streamlit dashboard.

## Dataset
[Amazon Product Reviews](https://www.kaggle.com/datasets/dhruvlotia/amazon-review-sentiment-analysis). Download the CSV into `data/`.

## Run
    pip install -r requirements.txt
    jupyter notebook notebooks/week5_nlp.ipynb   # Run All, this saves the model
    streamlit run app.py

## Method
Text cleaning (negations kept), TF-IDF with bigrams, Logistic Regression vs Naive Bayes, best model chosen by macro F1.

## Structure
- `notebooks/week5_nlp.ipynb`: analysis and training
- `app.py`: dashboard (Home, Data Overview, Sentiment Predictor)
- `utils.py`: shared loading and cleaning
- `models/`: saved model and vectorizer
