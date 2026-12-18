import json
import pickle
import random
from pathlib import Path
import joblib
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="NLP Portfolio", page_icon="🧠", layout="centered")

BASE_DIR = Path(__file__).parent
NLP1_DIR = BASE_DIR / "NLP1-End to End Chatbot"
NLP2_DIR = BASE_DIR / "NLP2-Text Generation Model"
NLP3_DIR = BASE_DIR / "NLP3-Next Word Prediction Model"


@st.cache_resource
def load_nlp1_assets():
    vectorizer = joblib.load(NLP1_DIR / "nlp1_vectorizer.joblib")
    model = joblib.load(NLP1_DIR / "nlp1_model.joblib")
    with open(NLP1_DIR / "nlp1_responses.json", "r", encoding="utf-8") as f:
        responses = json.load(f)
    return vectorizer, model, responses


@st.cache_resource
def load_nlp2_model():
    return load_model(NLP2_DIR / "shakespeare_lstm_256.keras")


@st.cache_resource
def load_nlp3_assets():
    model = load_model(NLP3_DIR / "sherlock_lstm.keras")
    with open(NLP3_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    max_sequence_len = model.input_shape[1] + 1
    return model, tokenizer, max_sequence_len


def reply_chatbot(text, vectorizer, model, responses):
    features = vectorizer.transform([text])
    intent = str(model.predict(features)[0])

    if isinstance(responses, dict):
        bucket = responses.get(intent, [])
        if isinstance(bucket, list) and bucket:
            return random.choice(bucket)
        if isinstance(bucket, str):
            return bucket
    elif isinstance(responses, list):
        for item in responses:
            if isinstance(item, dict) and str(item.get("tag")) == intent:
                opts = item.get("responses", [])
                if opts:
                    return random.choice(opts)
    return f"Intent: {intent}"


def generate_shakespeare_text(seed_text, model, length=120, temperature=0.8):
    seq_len = model.input_shape[1]
    vocab_size = model.output_shape[-1]
    chars = sorted(set(seed_text))
    if len(chars) < 2:
        chars = [chr(i) for i in range(32, 127)][:vocab_size]

    char_to_idx = {ch: i % vocab_size for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for ch, i in char_to_idx.items()}

    out = seed_text
    for _ in range(length):
        encoded = [char_to_idx.get(ch, 0) for ch in out[-seq_len:]]
        padded = pad_sequences([encoded], maxlen=seq_len, padding="pre")

        preds = model.predict(padded, verbose=0)
        last_logits = preds[0, -1] if preds.ndim == 3 else preds[0]
        last_logits = np.asarray(last_logits, dtype=np.float64).ravel()

        scaled = np.log(np.clip(last_logits, 1e-8, 1.0)) / max(temperature, 1e-3)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        next_id = int(np.random.choice(len(probs), p=probs))
        out += idx_to_char.get(next_id, " ")
    return out


def predict_next_word(seed_text, model, tokenizer, max_sequence_len):
    seq = pad_sequences(
        tokenizer.texts_to_sequences([seed_text]),
        maxlen=max_sequence_len - 1,
        padding="pre",
    )
    pred_id = int(np.argmax(model.predict(seq, verbose=0), axis=-1)[0])
    return tokenizer.index_word.get(pred_id, "")


st.title("Natural Language Processing (NLP) Portfolio")
st.sidebar.header("Select Project")

choice = st.sidebar.radio(
    "Projects",
    [
        "NLP1 - End to End Chatbot",
        "NLP2 - Text Generation Model",
        "NLP3 - Next Word Prediction Model",
    ],
)

if choice == "NLP1 - End to End Chatbot":
    st.subheader("End to End Chatbot")
    vectorizer, model, responses = load_nlp1_assets()
    user_msg = st.text_input("You:", placeholder="Type a message...")
    if st.button("Send") and user_msg.strip():
        answer = reply_chatbot(user_msg.strip(), vectorizer, model, responses)
        st.write("**Bot:**", answer)

elif choice == "NLP2 - Text Generation Model":
    st.subheader("Text Generation Model (Shakespeare LSTM)")
    model = load_nlp2_model()
    st.caption(
        "Not: `char_to_idx` dosyası ayrı kaydedilmediği için bu sekme modelin giriş/çıkış boyutlarını doğrulayarak çalışır."
    )
    seed_text = st.text_input("Seed text:", value="ROMEO:")
    length = st.slider("Characters to generate", min_value=20, max_value=300, value=120)
    temperature = st.slider("Temperature", min_value=0.2, max_value=1.5, value=0.8, step=0.1)
    if st.button("Generate") and seed_text.strip():
        st.text_area("Output", generate_shakespeare_text(seed_text, model, length, temperature), height=180)

elif choice == "NLP3 - Next Word Prediction Model":
    st.subheader("Next Word Prediction (Sherlock Holmes LSTM)")
    model, tokenizer, max_sequence_len = load_nlp3_assets()
    seed_text = st.text_input("Seed text:", value="sherlock holmes")
    num_words = st.slider("Words to predict", min_value=1, max_value=10, value=1)
    if st.button("Predict") and seed_text.strip():
        result = seed_text.strip()
        for _ in range(num_words):
            next_word = predict_next_word(result, model, tokenizer, max_sequence_len)
            if not next_word:
                break
            result += " " + next_word
        st.success(result)