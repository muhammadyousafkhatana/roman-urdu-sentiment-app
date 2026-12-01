# Roman Urdu Sentiment Analyzer

Social media posts, reviews, and comments in Pakistan are heavily written in Roman Urdu (Urdu written in the Latin alphabet), often mixed with English words, informal spelling, and punctuation. Standard sentiment tools built only for English struggle with this code-switched text, making it hard for businesses, creators, or analysts to quickly gauge whether comments are positive, negative, or neutral. This project provides a FastAPI backend and a lightweight web interface powered by a fine-tuned multilingual transformer model to classify Roman Urdu comments into **Negative**, **Neutral**, or **Positive** along with a confidence score[cite: 3, 4, 7, 8].

## Dataset
* **Name:** `Aimlab/Sentiment-Analysis-Roman-Urdu`[cite: 4, 6]
* **Link:** https://huggingface.co/datasets/Aimlab/Sentiment-Analysis-Roman-Urdu
* **Details:** 17,899 rows in the `train` split (17,898 kept after dropping 1 blank-label row), split 80/20 stratified (`random_state=42`) into ~14,318 training and ~3,580 test examples, with labels mapped to `0` (Negative), `1` (Neutral), and `2` (Positive)[cite: 4, 5, 6].

## Model
* **Base Model:** `distilbert-base-multilingual-cased`[cite: 5, 6]
* **Fine-Tuned Model on Hugging Face Hub:** https://huggingface.co/YOUR_HF_USERNAME/roman-urdu-sentiment[cite: 9]
* **Test Accuracy:** **79.16%** (well above the 38.5% majority-class baseline)[cite: 6]

## What the Web Page Looks Like
When opened through the running server, the page displays a **Roman Urdu Sentiment Analyzer** heading, a text box for entering a Roman Urdu comment, a **Check sentiment** button, and a result area that shows the predicted sentiment label (**Negative**, **Neutral**, or **Positive**) and confidence score[cite: 5, 8].

## How to Run Step by Step

1. **Clone the repository:
   git clone [https://github.com/YOUR_GITHUB_USERNAME/roman-urdu-sentiment-analyzer.git](https://github.com/YOUR_GITHUB_USERNAME/roman-urdu-sentiment-analyzer.git)
   cd roman-urdu-sentiment-analyzer

   Create and activate a virtual environment, then install dependenciesBashpython3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn pydantic transformers torch huggingface_hub
Get the roman-urdu-sentiment model folder
Download the fine-tuned model from https://huggingface.co/YOUR_HF_USERNAME/roman-urdu-sentiment and place it in ./roman-urdu-sentiment inside the project folder (or download it with huggingface-cli download YOUR_HF_USERNAME/roman-urdu-sentiment --local-dir roman-urdu-sentiment).   Start the FastAPI serverBashuvicorn main:app --reload --port 8000
Open the app in your browser
Visit http://127.0.0.1:8000 (do not open frontend/index.html directly as a file). Type a Roman Urdu comment and click Check sentiment.   
Before pushing to GitHub, double-check that `roman-urdu-sentiment/` is listed in `.gitignore` and is not included in your GitHub commit[cite: 9].
<img width="1920" height="1084" alt="Screenshot From 2026-11-29 17-27-41" src="https://github.com/user-attachments/assets/ac999a2c-eb50-4b2a-b6a4-f9f9a0cdf87d" />

