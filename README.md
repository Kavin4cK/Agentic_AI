<div align="center">

# 🧭 TravelMind — AI Travel Concierge

**An advanced AI-powered travel assistant built with LangGraph, FastAPI, and Next.js**

[![CI Pipeline](https://github.com/YOUR_USERNAME/travelmind/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/travelmind/actions)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15-black.svg)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Live Demo](#) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Docs](#api-documentation)

</div>

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **AI Agent with Tool Calling** | LangGraph-powered agent that autonomously decides when to search the web, check weather, or convert currencies |
| 🔍 **Real-Time Web Search** | DuckDuckGo integration for up-to-date travel info, visa requirements, and destination guides |
| 🌤️ **Weather Forecasts** | Current conditions + 3-day forecasts for any city worldwide |
| 💱 **Currency Conversion** | Live exchange rates for 150+ currencies |
| 📄 **RAG Document Upload** | Upload travel guides/PDFs — the AI reads and references them for personalized advice |
| 💬 **Conversation Memory** | SQLite-backed conversation history with full CRUD |
| 📊 **Performance Monitoring** | Built-in metrics dashboard tracking latency, tool usage, and error rates |
| 🎨 **Modern UI** | Glassmorphism dark theme with animations, built with Next.js + Tailwind CSS |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Frontend (Next.js)                │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────┐ │
│  │ Landing   │  │ Chat UI   │  │ Document Upload  │ │
│  │ Page      │  │ + Sidebar │  │ Modal            │ │
│  └──────────┘  └───────────┘  └──────────────────┘ │
└──────────────────────┬──────────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────────┐
│                  Backend (FastAPI)                   │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────┐ │
│  │ Chat API │  │ Doc API   │  │ Metrics API      │ │
│  └────┬─────┘  └─────┬─────┘  └──────────────────┘ │
│       │              │                              │
│  ┌────▼──────────────▼─────────────────────────┐    │
│  │         LangGraph Agent Workflow             │    │
│  │  ┌──────┐    ┌───────┐    ┌──────────────┐  │    │
│  │  │ Chat │───▶│ Tools │───▶│ Chat (Final) │  │    │
│  │  │ Node │◀───│ Node  │    │   Response   │  │    │
│  │  └──────┘    └───────┘    └──────────────┘  │    │
│  └─────────────────────────────────────────────┘    │
│       │              │                              │
│  ┌────▼────┐   ┌─────▼─────┐  ┌────────────────┐   │
│  │ SQLite  │   │ ChromaDB  │  │ Logging &      │   │
│  │ (History)│  │ (Vectors) │  │ Monitoring     │   │
│  └─────────┘   └───────────┘  └────────────────┘   │
└─────────────────────────────────────────────────────┘
```

### Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Next.js 15, TypeScript, Tailwind CSS |
| **Backend** | FastAPI, Python 3.12 |
| **AI Framework** | LangGraph, LangChain |
| **LLM** | Google Gemini (free tier) |
| **Vector Store** | ChromaDB |
| **Database** | SQLite (with async support) |
| **Tools** | DuckDuckGo Search, wttr.in, ExchangeRate API |
| **CI/CD** | GitHub Actions |
| **Monitoring** | Custom metrics + structured logging |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12+** — [Download](https://www.python.org/downloads/)
- **Node.js 20+** — [Download](https://nodejs.org/)
- **Google Gemini API Key** (free) — [Get one here](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/travelmind.git
cd travelmind
```

### 2. Set Up Environment Variables

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Start the Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
python main.py
```

Backend will be running at `http://localhost:8000`
- API Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 4. Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend will be running at `http://localhost:3000`

---

## 📡 API Documentation

Interactive API documentation is available at `http://localhost:8000/docs` when the backend is running.

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat/` | Send a message to the AI agent |
| `POST` | `/api/chat/new` | Create a new conversation |
| `GET` | `/api/chat/conversations` | List all conversations |
| `GET` | `/api/chat/conversations/{id}` | Get conversation messages |
| `DELETE` | `/api/chat/conversations/{id}` | Delete a conversation |
| `POST` | `/api/documents/upload` | Upload a document for RAG |
| `GET` | `/api/documents/` | List uploaded documents |
| `DELETE` | `/api/documents/{id}` | Delete a document |
| `GET` | `/health` | Health check |
| `GET` | `/api/metrics` | Performance metrics |

---

## 🧪 Running Tests

```bash
cd backend
python -m pytest tests/ -v
```

---

## 📁 Project Structure

```
agenticai/
├── .github/workflows/ci.yml     # CI pipeline
├── .env.example                  # Environment template
├── README.md                     # This file
├── backend/
│   ├── main.py                   # FastAPI entry point
│   ├── config.py                 # Configuration
│   ├── database.py               # SQLite async database
│   ├── requirements.txt          # Python dependencies
│   ├── Dockerfile                # Container deployment
│   ├── agent/
│   │   ├── graph.py              # LangGraph agent workflow
│   │   ├── tools.py              # Agent tools (search, weather, currency)
│   │   └── prompts.py            # System prompts
│   ├── rag/
│   │   └── engine.py             # RAG with ChromaDB
│   ├── routes/
│   │   ├── chat.py               # Chat API endpoints
│   │   └── documents.py          # Document API endpoints
│   ├── monitoring/
│   │   ├── logger.py             # Structured logging
│   │   └── metrics.py            # Performance metrics
│   └── tests/
│       └── test_api.py           # API tests
└── frontend/
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx        # Root layout with SEO
    │   │   ├── page.tsx          # Landing page
    │   │   ├── chat/page.tsx     # Chat interface
    │   │   └── globals.css       # Theme & animations
    │   └── lib/
    │       └── api.ts            # API client
    ├── next.config.ts            # API proxy config
    └── package.json
```

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">
  Built with ❤️ using LangGraph + Next.js
</div>
