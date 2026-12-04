
import joblib
import streamlit as st
import utils  # noqa: F401

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="S",
    layout="centered"
)

# ---------- Load Model ----------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()


# ---------- Custom CSS ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --sage: #D4E09B;
    --cream: #F6F4D2;
    --green: #CBDFBD;
    --peach: #F19C79;
    --terracotta: #A44A3F;
    --dark: #493C35;
    --muted: #75665B;
}

/* Background */
.stApp {
    background:
        radial-gradient(circle at 10% 10%, #D4E09B 0%, transparent 35%),
        radial-gradient(circle at 90% 85%, #F19C79 0%, transparent 30%),
        linear-gradient(135deg, #F6F4D2, #CBDFBD);

    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 850px;
    padding: 3rem 1.5rem 4rem;
}

/* Glass Header */
.glass-card {
    background: rgba(255, 255, 255, 0.38);
    border: 1px solid rgba(255, 255, 255, 0.75);
    border-radius: 28px;
    padding: clamp(22px, 5vw, 48px);

    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);

    box-shadow: 0 12px 45px rgba(73, 60, 53, 0.10);
}

.eyebrow {
    display: inline-block;
    background: rgba(212, 224, 155, 0.7);
    color: #59623D;
    border-radius: 30px;
    padding: 8px 15px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 20px;
}

.hero-title {
    color: var(--dark);
    font-size: clamp(34px, 6vw, 54px);
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
    letter-spacing: -1.5px;
}

.hero-title span {
    color: var(--terracotta);
}

.hero-subtitle {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.8;
    margin-top: 18px;
}

/* Input Label */
div[data-testid="stTextArea"] label {
    color: var(--dark) !important;
    font-weight: 700 !important;
    font-size: 15px !important;
}

/* Text Area - Glass Effect */
div[data-testid="stTextArea"] > div {
    background: rgba(255, 255, 255, 0.38) !important;
    border: 1px solid rgba(255, 255, 255, 0.85) !important;
    border-radius: 18px !important;

    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);

    box-shadow:
        0 8px 25px rgba(73, 60, 53, 0.07),
        inset 0 1px 3px rgba(255, 255, 255, 0.6);

    overflow: hidden;
    transition: all 0.3s ease;
}

/* Force Text and Background Colors */
div[data-testid="stTextArea"] textarea {
    background: transparent !important;
    background-color: transparent !important;

    color: #493C35 !important;
    -webkit-text-fill-color: #493C35 !important;
    caret-color: #A44A3F !important;

    border: none !important;
    box-shadow: none !important;

    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;

    padding: 18px !important;
    min-height: 170px !important;
}

/* Placeholder */
div[data-testid="stTextArea"] textarea::placeholder {
    color: #75665B !important;
    -webkit-text-fill-color: #75665B !important;
    opacity: 0.85 !important;
}

/* Input Focus */
div[data-testid="stTextArea"] > div:focus-within {
    border-color: #A44A3F !important;
    box-shadow: 0 0 0 3px rgba(164, 74, 63, 0.12) !important;
}

/* Helper Text */
div[data-testid="stCaptionContainer"] p {
    color: #75665B !important;
    font-size: 12px;
}

/* Glass Analyze Button */
.stButton button {
    width: 100%;
    min-height: 54px;

    background: rgba(164, 74, 63, 0.65) !important;
    color: white !important;

    border: 1px solid rgba(255, 255, 255, 0.8) !important;
    border-radius: 16px !important;

    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);

    box-shadow:
        0 8px 25px rgba(164, 74, 63, 0.15),
        inset 0 1px 3px rgba(255, 255, 255, 0.35);

    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    font-weight: 700 !important;

    transition: all 0.3s ease;
}

.stButton button:hover {
    background: rgba(164, 74, 63, 0.85) !important;
    color: white !important;
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(164, 74, 63, 0.22);
}

/* Result Card */
.result-card {
    margin-top: 25px;
    padding: 30px 20px;

    border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 22px;

    background: rgba(255, 255, 255, 0.40);

    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);

    box-shadow: 0 8px 25px rgba(73, 60, 53, 0.08);
    text-align: center;
}

.result-icon {
    width: 48px;
    height: 48px;
    border-radius: 50%;

    display: flex;
    align-items: center;
    justify-content: center;

    margin: 0 auto 15px;

    color: white;
    font-size: 23px;
    font-weight: 700;
}

.result-card h3 {
    font-size: 23px;
    font-weight: 800;
    margin: 0 0 8px;
}

.result-card p {
    color: var(--muted);
    font-size: 14px;
    margin: 0;
}

.probability {
    font-size: 34px;
    font-weight: 800;
    margin: 15px 0 5px;
}

/* Footer */
.footer-text {
    color: #75665B;
    text-align: center;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 30px;
}

/* Mobile */
@media (max-width: 600px) {
    .block-container {
        padding: 1.5rem 0.8rem 2rem;
    }

    .glass-card {
        border-radius: 20px;
    }

    .hero-subtitle {
        font-size: 14px;
    }

    .result-card {
        padding: 24px 15px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------- Header ----------
st.html("""
<div class="glass-card">
    <div class="eyebrow">AI POWERED TEXT ANALYSIS</div>
    <h1 class="hero-title">
        Is it <span>Spam</span><br>or Not?
    </h1>
    <p class="hero-subtitle">
        Your intelligent message checker. Paste any SMS or email
        below and identify suspicious messages.
    </p>
</div>
""")


st.write("")


# ---------- Message Input ----------
msg = st.text_area(
    "Enter your message",
    placeholder="Paste your SMS or email here...",
    height=100,
    key="message"
)

st.caption("Tip: Paste the complete message for better predictions.")

st.write("")


# ---------- Prediction ----------
if st.button("Analyze Message", use_container_width=True):

    if not msg.strip():
        st.warning("Please enter a message before analyzing.")

    else:
        prob = model.predict_proba([msg])[0][1]

        if prob >= 0.8:
            icon = "!"
            status = "Likely Spam"
            description = "This message has a high spam probability."
            color = "#A44A3F"
            bg = "rgba(241, 156, 121, 0.25)"

        elif prob >= 0.4:
            icon = "?"
            status = "Suspicious Message"
            description = "This message needs further attention."
            color = "#A44A3F"
            bg = "rgba(212, 224, 155, 0.4)"

        else:
            icon = "✓"
            status = "Likely Not Spam"
            description = "This message appears to be legitimate."
            color = "#526B45"
            bg = "rgba(203, 223, 189, 0.5)"

        # Use st.html to render actual HTML, not Markdown
        st.html(f"""
        <div class="result-card" style="background: {bg};">
            <div class="result-icon" style="background: {color};">
                {icon}
            </div>

            <h3 style="color: {color};">{status}</h3>

            <p>{description}</p>

            <div class="probability" style="color: {color};">
                {prob:.0%}
            </div>

            <p>Spam probability</p>
        </div>
        """)


# ---------- Footer ----------
# st.html("""
# <div class="footer-text">
#     Built with Python · Streamlit · Machine Learning
#     <br>
#     Stay safe. Think before you click.
# </div>
# """)
