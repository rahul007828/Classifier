# 🤖 AI Text Classifier

A Python-based text classification project demonstrating two different approaches to classification:

1. **LLM-based sentiment classification** using the Groq API
2. **Local zero-shot classification** using a Hugging Face NLI model

The project demonstrates how an AI Engineer can choose between an API-based LLM and a locally running NLP model depending on the use case.

---

## 🚀 Features

### LLM Sentiment Classification

- Uses the Groq API
- Classifies text as:
  - Positive
  - Negative
  - Neutral
- Uses controlled prompting
- Uses deterministic generation with `temperature=0`

### Zero-Shot Classification

- Runs locally using Hugging Face Transformers
- Uses `facebook/bart-large-mnli`
- Accepts custom candidate labels
- Produces ranked classification scores
- Does not require training a new classifier for every category

---

## 🧠 Project Architecture

```text
                    AI CLASSIFICATION APP
                            │
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           ▼
      LLM SENTIMENT                ZERO-SHOT MODEL
              │                           │
          Groq API                  Hugging Face
              │                           │
     Positive / Negative             Custom Labels
          / Neutral                       │
                                      Scores
```

---

## 🛠️ Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| Groq API | LLM-based classification |
| Hugging Face Transformers | Local NLP inference |
| PyTorch | Model execution |
| BART-MNLI | Zero-shot classification |
| python-dotenv | Environment variable management |

---

## 📁 Project Structure

```text
02-classifier/
│
├── classifier.py
├── zero_shot_classifier.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env                 # Not committed
```

---

## 1️⃣ LLM Sentiment Classification

The first approach uses a Groq-hosted LLM.

### Workflow

```text
Text
  ↓
Prompt
  ↓
Groq API
  ↓
LLM
  ↓
Positive / Negative / Neutral
```

Example:

```text
Input:
I absolutely love this product!

Output:
Positive
```

Another example:

```text
Input:
The delivery was extremely late and disappointing.

Output:
Negative
```

---

## 2️⃣ Zero-Shot Classification

The second approach uses a pretrained Natural Language Inference model locally.

Model:

```text
facebook/bart-large-mnli
```

### Workflow

```text
Text
  ↓
NLI Model
  ↓
Candidate Labels
  ↓
Ranked Scores
  ↓
Best Label
```

Example:

```text
Text:
The flight was delayed for six hours.

Labels:
travel
technology
finance
sports
```

Possible result:

```text
travel       0.9715
technology   0.0197
finance      0.0045
sports       0.0043
```

Best label:

```text
travel
```

---

## 🔬 Why Zero-Shot Classification?

Traditional classification usually requires training a model for a particular set of categories.

Zero-shot classification allows us to provide candidate labels at runtime.

For example:

```text
technology
finance
sports
travel
customer service
```

The model can rank these labels without us training a new classifier specifically for this task.

---

## ⚖️ LLM vs Zero-Shot Classification

| Feature | Groq LLM | Local Zero-Shot |
|---|---|---|
| Model location | API | Local |
| Internet required | Yes | Only initially for model download |
| API cost | Yes | No per-request API cost |
| Custom labels | Yes | Yes |
| Flexibility | Very high | High |
| Latency | Network dependent | Hardware dependent |
| Privacy | Data sent to provider | Can remain local |
| Setup | Simple | Larger model download |

---

## ▶️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/rahul007828/ai-text-classifier.git
```

### 2. Open the project

```bash
cd ai-text-classifier
```

### 3. Create a virtual environment

Windows:

```bash
python -m venv .venv
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure Groq

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit the `.env` file.

---

## ▶️ Running the Application

Run:

```bash
python classifier.py
```

The application provides:

```text
1. LLM Sentiment Classification
2. Local Zero-Shot Classification
3. Exit
```

---

## 🧪 Example

### Sentiment Classification

```text
Enter text:
I absolutely love this laptop!

Sentiment:
Positive
```

### Zero-Shot Classification

```text
Labels:
technology, finance, sports, travel

Enter text:
The football team won the championship.

Best label:
sports
```

---

## 📚 What I Learned

This project helped me understand:

- Text classification
- Prompt-based classification
- LLM-based inference
- Zero-shot learning
- Natural Language Inference
- Hugging Face Transformers
- Running NLP models locally
- Candidate label ranking
- Classification confidence scores
- API-based vs local AI systems
- Choosing an appropriate model for a task

---

## 🔮 Future Improvements

Possible future improvements:

- Batch classification
- CSV input/output
- Classification evaluation metrics
- Accuracy testing against labeled datasets
- Web interface
- REST API using FastAPI
- Model comparison
- Classification logging
- GPU acceleration

---

## 👨‍💻 Author

**Rahul Dheeraj**

Aspiring AI Engineer focused on:

```text
Python
Machine Learning
Generative AI
LLM Applications
RAG
AI Agents
```

---

⭐ If you find this project useful, feel free to star the repository.
