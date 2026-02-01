import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from utils import clean_text
from sentiment import analyze_sentiment

st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    layout="centered"
)

st.title("🐦 Twitter Comment Sentiment Analysis")
st.write("Analyze public opinion using NLP and Python")

# ----------------------------
# INPUT
# ----------------------------
user_input = st.text_area(
    "Enter Twitter comment",
    placeholder="Type a tweet here..."
)

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a comment")
    else:
        clean = clean_text(user_input)
        sentiment, score = analyze_sentiment(clean)

        st.subheader("Result")
        st.write(f"**Sentiment:** {sentiment}")
        st.write(f"**Polarity Score:** {round(score, 3)}")

# ----------------------------
# CSV UPLOAD
# ----------------------------
st.divider()
st.subheader("📂 Bulk Analysis (CSV)")

uploaded_file = st.file_uploader("Upload CSV with 'comment' column", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df["clean_comment"] = df["comment"].apply(clean_text)

    results = df["clean_comment"].apply(analyze_sentiment)
    df["sentiment"] = results.apply(lambda x: x[0])
    df["polarity"] = results.apply(lambda x: x[1])

    st.dataframe(df)

    # Word Cloud
    text = " ".join(df["clean_comment"])
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)

    st.subheader("☁️ Word Cloud")
    fig, ax = plt.subplots()
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    # Download
    st.download_button(
        "⬇️ Download Results",
        df.to_csv(index=False),
        file_name="sentiment_results.csv",
        mime="text/csv"
    )
