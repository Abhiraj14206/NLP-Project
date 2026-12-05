import re
import joblib
import streamlit as st
from text_utils import clean_text
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag

st.set_page_config(page_title="Fashion Review Analytics", page_icon="🛍️", layout="centered")

@st.cache_resource
def load_pipeline():
    return joblib.load("recommend_pipeline.pkl")

st.title("Fashion Review Analytics")
st.write("Analyse a customer review and identify products that may need quality-team attention.")

with st.sidebar:
    st.header("Example reviews")
    examples = [
        ("Positive", "Perfect fit and beautiful colour. The fabric is soft and comfortable."),
        ("Negative", "Very poor quality. The stitching came apart and the material feels cheap."),
        ("Mixed", "Lovely colour but the dress runs very small.")
    ]
    for label, example in examples:
        st.markdown(f"**{label}:** {example}")
    st.divider()
    st.subheader("About this project")
    st.write("An NLP practical project that predicts whether a customer recommends a fashion product using review text.")
    threshold = st.slider("Flagging threshold (probability not recommending)", 0.0, 1.0, 0.5, 0.05)

title = st.text_input("Review title", placeholder="e.g. Lovely dress but small")
review = st.text_area("Review text", placeholder="Paste the customer's review here...", height=150)

if st.button("Analyse", type="primary"):
    if not review.strip():
        st.warning("Please enter a review")
    else:
        pipeline = load_pipeline()
        full_text = (title.strip() + " " + review.strip()).strip()
        cleaned = clean_text(full_text)
        probabilities = pipeline.predict_proba([cleaned])[0]
        classes = list(pipeline.classes_)
        p_recommend = float(probabilities[classes.index(1)])
        p_not_recommend = float(probabilities[classes.index(0)])
        prediction = int(p_recommend >= p_not_recommend)

        if prediction == 1:
            st.success("Customer would recommend ✅")
        else:
            st.error("Customer would NOT recommend ⚠️")

        st.metric("Probability of recommending", f"{p_recommend*100:.1f}%")
        st.progress(max(0.0, min(1.0, p_recommend)))
        st.caption(f"Probability of not recommending: {p_not_recommend*100:.1f}%")
        if p_not_recommend > threshold:
            st.warning("Send to quality team")

        words = re.findall(r"\b\w+\b", full_text)
        exclamations = len(re.findall(r"!", full_text))
        caps_words = re.findall(r"\b[A-Z]{3,}\b", full_text)
        st.subheader("Review statistics")
        c1,c2,c3 = st.columns(3)
        c1.metric("Word count", len(words))
        c2.metric("Exclamation marks", exclamations)
        c3.metric("ALL-CAPS words", len(caps_words))

        with st.expander("Adjective + noun phrases (POS tagging)"):
            try:
                tagged = pos_tag(word_tokenize(review))
                phrases = [f"{tagged[i][0]} {tagged[i+1][0]}"
                           for i in range(len(tagged)-1)
                           if tagged[i][1] == "JJ" and tagged[i+1][1] in ("NN","NNS")]
                st.write(phrases if phrases else "No adjective + noun phrases found.")
            except LookupError:
                st.info("POS tagger data is unavailable. Run the NLTK downloads in text_utils.py.")
