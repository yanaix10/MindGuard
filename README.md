---
title: MindGuard
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
license: mit
---

# 🛡️ MindGuard — AI-Powered Mental Health Screening & Clinical Decision Support

> Multi-dimensional NLP platform combining fine-tuned BERT, FAISS vector search, LangChain RAG, Plutchik emotion profiling, cognitive distortion detection, and validated clinical instruments — with a gamified React frontend, multilingual voice I/O, and a CBT-trained AI companion.

**🌐 Live Demo:** [mindguard-delta.vercel.app](https://mindguard-delta.vercel.app)
**💻 GitHub:** [github.com/yanaix10/MindGuard](https://github.com/yanaix10/MindGuard)

---

## Problem

Mental health disorders affect **1 in 4 people globally**, yet **75% never receive treatment**. Current digital tools are either too simplistic (single questionnaires) or clinically opaque (black-box predictions). MindGuard bridges this gap with a **transparent, multi-factor ML pipeline** that users can literally watch processing their text in real-time.

---

## Key Features (15 Interactive Pages)

| # | Feature | ML/Tech Used |
|---|---------|-------------|
| 1 | **Deep Analysis** | 6-dimension NLP: BERT + Emotions + Distortions + Linguistics + Risk + RAG |
| 2 | **Emotion Challenge** | Gamified ML education — guess the emotion, see AI's analysis |
| 3 | **ML Pipeline Visualizer** | Watch tokenization → embedding → FAISS → classify live |
| 4 | **CBT AI Companion** | LLM / RAG backend + NLP context + multilingual + voice I/O |
| 5 | **Thought Reframer** | Cognitive distortion detection + automatic reframing (CBT) |
| 6 | **PHQ-9** | Validated depression screening (Kroenke et al., 2001) |
| 7 | **GAD-7** | Validated anxiety screening (Spitzer et al., 2006) |
| 8 | **Daily Check-in** | 4-axis wellness tracking (mood/sleep/energy/social) |
| 9 | **Breathing Exercise** | 4-7-8 technique + 5-4-3-2-1 grounding (animated) |
| 10 | **Mood Journal** | NLP-analyzed entries with pattern detection |
| 11 | **Rewards** | 12 badges, XP system, levels (gamification) |
| 12 | **Resources** | 8 video+article cards, filterable by category |
| 13 | **Analytics** | Recharts: mood trends + classification distribution |
| 14 | **Voice I/O** | Speech-to-text + text-to-speech, auto language detection |
| 15 | **Dr. Milo** | Animated AI guide character on every page |

---

## Architecture

```
┌─────────────────────────────────────┐
│    VERCEL (React Frontend)          │
│    15 pages, Framer Motion,         │
│    Voice I/O, Recharts              │
└──────────────┬──────────────────────┘
               │ HTTPS API
               ▼
┌─────────────────────────────────────┐
│    RENDER (FastAPI Backend)         │
│    /health · /screen · /chat        │
│                                     │
│  Full ML Mode (Docker / HF Spaces): │
│  Text → BERT Classifier (F1=0.87)   │
│       → FAISS Vector Search (384d)  │
│       → RAG Response Generator      │
│                                     │
│  Lite Mode (Render Free 512MB):     │
│  Text → Keyword Classifier          │
│       → Lexical KB Retrieval        │
│       → CBT Response Generator      │
└─────────────────────────────────────┘
```

---

## Model Performance

| Metric | Score |
|--------|-------|
| **F1 (macro)** | 0.87 |
| **AUC-ROC** | 0.92 |
| **Precision** | 0.89 |
| **Recall** | 0.85 |
| **Dataset** | 200K Reddit posts |
| **Training** | BERT-base, 4 epochs, AdamW |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML Model** | PyTorch + Transformers (BERT-base-uncased) |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 (384-dim) |
| **Vector Store** | FAISS |
| **RAG** | LangChain + HuggingFace Embeddings (with pure-Python fallback) |
| **Backend** | FastAPI (Render / Docker) + Gradio (`app.py`) |
| **Frontend** | React 18 + Vite + TailwindCSS + Framer Motion |
| **Charts** | Recharts |
| **Voice** | Web Speech API (input + output, multilingual) |
| **Clinical** | PHQ-9, GAD-7 (validated instruments) |
| **Deployment** | Vercel (frontend) + Render (backend) |

---

## Project Structure

```
MindGuard/
├── app.py                     # Gradio app
├── render.yaml                # Render Blueprint configuration
├── Dockerfile                 # Container config for FastAPI backend
├── model/
│   ├── classifier.py          # BERT + classification head architecture
│   ├── train.py               # Training loop with warmup scheduling
│   ├── evaluate.py            # Metrics computation (F1, AUC-ROC)
│   ├── predict.py             # Inference pipeline
│   ├── dataset.py             # PyTorch Dataset for tokenized inputs
│   └── config.py              # Hyperparameters and paths
├── backend/
│   ├── requirements.txt       # Full ML backend dependencies
│   ├── requirements.lite.txt  # Lightweight dependencies (Render Free tier)
│   └── app/
│       ├── main.py            # FastAPI server (/screen, /chat, /health)
│       ├── rag_pipeline.py    # FAISS + LangChain RAG (with lite fallback)
│       └── schemas.py         # Pydantic request/response models
├── frontend/
│   ├── vercel.json            # SPA rewrite config for Vercel
│   └── src/                   # React app (15 pages, hooks, utils)
├── notebooks/
│   └── 01_eda_and_training.ipynb
├── scripts/
│   ├── preprocess_data.py
│   └── build_vector_store.py
└── tests/
    ├── test_classifier.py
    └── test_rag_pipeline.py
```

---

## Environment Variables & API Keys

See [`.env.example`](.env.example) for all supported variables.

### Frontend (Vercel)
| Variable | Required? | Description |
|----------|-----------|-------------|
| `VITE_API_URL` | Recommended | Deployed FastAPI backend URL on Render (e.g. `https://mindguard-api.onrender.com`) |
| `VITE_LLM_API_URL` | Optional | Optional external LLM proxy endpoint accepting `{ "prompt": "..." }` and returning `{ "text": "..." }`. Do **not** put private provider keys (`OPENAI_API_KEY`, etc.) in `VITE_*` variables because they are exposed to browsers. |
| `VITE_HF_API_URL` | Optional | Optional Gradio / Hugging Face Space URL if you deploy `app.py` separately |

### Backend (Render / Local)
| Variable | Required? | Description |
|----------|-----------|-------------|
| `ALLOWED_ORIGINS` | Recommended | Comma-separated CORS origins (e.g. `https://your-app.vercel.app,http://localhost:3000`) |
| `PORT` | Auto on Render | Port to bind (`uvicorn` defaults to `8000` locally) |
| `ENABLE_ML` | Optional | Set `true` only when `saved_models/best_model.pt` and `torch` are installed (default `false` in `render.yaml`) |
| `ENABLE_EMBEDDINGS` | Optional | Set `true` when `sentence-transformers` and `faiss-cpu` are installed (default `false` in `render.yaml`) |
| `MODEL_PATH` | Optional | Path to trained model directory (`./saved_models`) |
| `FAISS_INDEX_PATH` | Optional | Path to cached FAISS index (`./data/faiss_index`) |
| `HF_TOKEN` | Optional | Hugging Face token for higher Hub download rate limits / gated models |

---

## Quick Start

### Frontend (React)
```bash
cd frontend
npm install
npm run dev
```

### Backend API (FastAPI — lite mode)
```bash
pip install -r backend/requirements.lite.txt
ENABLE_ML=false ENABLE_EMBEDDINGS=false uvicorn backend.app.main:app --reload --port 8000
```

### Backend API (Full ML mode)
```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

### Gradio App
```bash
pip install -r requirements.txt
python app.py
```

### Train the Model
```bash
cd model
python train.py
```

---

## Clinical Instruments

- **PHQ-9** (Kroenke et al., 2001): Depression screening — 0-4 Minimal, 5-9 Mild, 10-14 Moderate, 15-19 Moderately Severe, 20-27 Severe
- **GAD-7** (Spitzer et al., 2006): Anxiety screening — 0-4 Minimal, 5-9 Mild, 10-14 Moderate, 15-21 Severe

---

## Risk Scoring Algorithm

```
Risk = 0.40 × Keyword Severity
     + 0.25 × Emotional Distress (Plutchik)
     + 0.20 × Cognitive Distortion Count
     + 0.15 × Linguistic Biomarkers
```

---

## License

MIT — For educational and research purposes.

---

**Built by Naitik Yadav**

⚠️ *MindGuard is NOT a medical device. If in crisis, call 988 or text HOME to 741741.*
