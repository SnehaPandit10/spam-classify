import re

# Words that only appear because the Enron "ham" emails come from Enron employees.
# Removing them stops the model from learning "mentions Enron => not spam".
_DATASET_LEAK = re.compile(r"\b(enron|ect|hou|hpl|houston)\b")


def normalize(text):
    """Light normalisation used by the multi-source model (works for SMS and email)."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"[£$€]", " moneysym ", text)
    text = re.sub(r"\d{5,}", " longnumber ", text)   # phone numbers / OTPs / shortcodes
    text = _DATASET_LEAK.sub(" ", text)
    return text