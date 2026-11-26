from transformers import pipeline


# ============================================================
# 1. LOAD MODEL
# ============================================================

print("Loading zero-shot classification model...")
print()

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

print("Model loaded successfully!")
print()


# ============================================================
# 2. TEXTS TO CLASSIFY
# ============================================================

texts = [
    "I bought a new laptop and the processor is very fast.",

    "The price of Bitcoin increased significantly today.",

    "The football team won the championship yesterday.",

    "My flight was cancelled and I had to stay at the airport.",

    "The customer support team was very helpful."
]


# ============================================================
# 3. CANDIDATE LABELS
# ============================================================

candidate_labels = [
    "technology",
    "finance",
    "sports",
    "travel",
    "customer service"
]


# ============================================================
# 4. DISPLAY HEADER
# ============================================================

print("========================================")
print("       ZERO-SHOT CLASSIFIER")
print("========================================")


# ============================================================
# 5. CLASSIFY EACH TEXT
# ============================================================

for text in texts:

    result = classifier(
        text,
        candidate_labels
    )

    best_label = result["labels"][0]
    confidence = result["scores"][0]

    print()
    print("----------------------------------------")

    print(f"Text:")
    print(text)

    print()
    print("Classification:")

    for label, score in zip(
        result["labels"],
        result["scores"]
    ):

        print(
            f"{label:<20} {score:.4f}"
        )

    print()
    print(f"Best label: {best_label}")
    print(f"Confidence: {confidence:.4f}")


# ============================================================
# 6. FINISHED
# ============================================================

print()
print("========================================")
print("Classification completed.")
print("========================================")
