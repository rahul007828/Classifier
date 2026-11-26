import os

from dotenv import load_dotenv
from groq import Groq
from transformers import pipeline


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "openai/gpt-oss-20b"


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")


# ============================================================
# GROQ CLIENT
# ============================================================

client = None

if api_key:
    client = Groq(api_key=api_key)


# ============================================================
# ZERO-SHOT MODEL
# ============================================================

zero_shot_classifier = None


def load_zero_shot_model():

    global zero_shot_classifier

    if zero_shot_classifier is None:

        print()
        print("Loading zero-shot model...")
        print("This may take some time on the first run.")
        print()

        zero_shot_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )

        print("Zero-shot model loaded successfully.")


# ============================================================
# LLM SENTIMENT CLASSIFICATION
# ============================================================

def classify_sentiment(text):

    if client is None:

        print()
        print("ERROR: GROQ_API_KEY was not found.")
        print("Add your API key to the .env file.")
        return None

    prompt = f"""
Classify the sentiment of the following text.

Text:
{text}

Choose exactly one label:

Positive
Negative
Neutral

Return only the label.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()


# ============================================================
# ZERO-SHOT CLASSIFICATION
# ============================================================

def classify_zero_shot(text, candidate_labels):

    load_zero_shot_model()

    result = zero_shot_classifier(
        text,
        candidate_labels
    )

    return result


# ============================================================
# LLM SENTIMENT MODE
# ============================================================

def sentiment_mode():

    print()
    print("========================================")
    print("       LLM SENTIMENT CLASSIFIER")
    print("========================================")

    print()
    print("Type 'exit' to return to the main menu.")

    while True:

        text = input("\nEnter text: ")

        if text.lower() == "exit":
            break

        if not text.strip():
            print("Please enter some text.")
            continue

        sentiment = classify_sentiment(text)

        if sentiment:

            print()
            print("----------------------------------------")
            print(f"Text: {text}")
            print(f"Sentiment: {sentiment}")
            print("----------------------------------------")


# ============================================================
# ZERO-SHOT MODE
# ============================================================

def zero_shot_mode():

    print()
    print("========================================")
    print("       ZERO-SHOT CLASSIFIER")
    print("========================================")

    print()
    print("Enter your candidate labels.")

    print(
        "Example: technology, finance, sports, travel"
    )

    labels_input = input("\nLabels: ")

    candidate_labels = [
        label.strip()
        for label in labels_input.split(",")
        if label.strip()
    ]

    if len(candidate_labels) < 2:

        print()
        print("Please provide at least 2 labels.")
        return

    print()
    print("Candidate labels:")

    for label in candidate_labels:
        print(f"- {label}")

    print()
    print("Type 'exit' to return to the main menu.")

    while True:

        text = input("\nEnter text: ")

        if text.lower() == "exit":
            break

        if not text.strip():
            print("Please enter some text.")
            continue

        result = classify_zero_shot(
            text,
            candidate_labels
        )

        print()
        print("----------------------------------------")
        print(f"Text: {text}")
        print()
        print("Classification results:")
        print("----------------------------------------")

        for label, score in zip(
            result["labels"],
            result["scores"]
        ):

            print(
                f"{label:<20} {score:.4f}"
            )

        print("----------------------------------------")

        print(
            f"Best label: {result['labels'][0]}"
        )

        print(
            f"Score: {result['scores'][0]:.4f}"
        )

        print("----------------------------------------")


# ============================================================
# MAIN MENU
# ============================================================

def main():

    while True:

        print()
        print("========================================")
        print("          AI CLASSIFICATION APP")
        print("========================================")

        print()
        print("1. LLM Sentiment Classification")
        print("2. Local Zero-Shot Classification")
        print("3. Exit")

        choice = input("\nChoose an option: ")

        if choice == "1":

            sentiment_mode()

        elif choice == "2":

            zero_shot_mode()

        elif choice == "3":

            print()
            print("Goodbye!")
            break

        else:

            print()
            print("Invalid choice. Please select 1, 2, or 3.")


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
