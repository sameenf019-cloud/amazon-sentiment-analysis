import joblib
import matplotlib.pyplot as plt
import streamlit as st
from wordcloud import WordCloud

from utils import clean_text, load_data

st.set_page_config(page_title="Review Sentiment", page_icon="ðŸ’¬")


@st.cache_resource
def load_model():
    return joblib.load("models/model.joblib"), joblib.load("models/vectorizer.joblib")


@st.cache_data
def get_data():
    return load_data()


page = st.sidebar.radio("Pages", ["Home", "Data Overview", "Sentiment Predictor"])

if page == "Home":
    st.title("Amazon Review Sentiment Analysis")
    st.write("This app predicts whether a product review is **positive** or **negative** "
             "using TF-IDF features and a machine learning classifier.")
    st.write("**Dataset:** Amazon customer reviews with sentiment labels (Kaggle).")
    st.metric("Reviews after cleaning", f"{len(get_data()):,}")

elif page == "Data Overview":
    st.title("Data Overview")
    df = get_data()
    st.subheader("Class distribution")
    fig, ax = plt.subplots(); df["sentiment"].value_counts().plot(kind="bar", ax=ax, rot=0); st.pyplot(fig)
    st.subheader("Word clouds")
    for column, label in zip(st.columns(2), ["positive", "negative"]):
        text = " ".join(df.loc[df["sentiment"] == label, "clean"])
        cloud = WordCloud(width=600, height=400, background_color="white").generate(text)
        column.image(cloud.to_array(), caption=f"{label.title()} reviews")

else:
    st.title("Sentiment Predictor")
    review = st.text_area("Type a review")
    if st.button("Predict"):
        model, vectorizer = load_model()
        features = vectorizer.transform([clean_text(review)])
        if features.nnz == 0:
            st.warning("No known words found. Please write a longer review in English.")
        else:
            probs = model.predict_proba(features)[0]
            best = probs.argmax()
            label = model.classes_[best]
            show = st.success if label == "positive" else st.error
            show(f"Sentiment: {label.title()}")
            st.metric("Confidence", f"{probs[best]:.1%}")

