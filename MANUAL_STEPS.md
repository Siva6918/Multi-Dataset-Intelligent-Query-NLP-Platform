# Manual Deployment & Setup Steps

## 1. Local Development (Zero External Daemons Required)
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Create and activate the Python 3.12 virtual environment:
   ```bash
   uv venv .venv --python 3.12
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```
3. Download the 5 public datasets, ingest into local SQLite + JSON-Mongo store, and build the quantized ONNX index:
   ```bash
   python scripts/download_datasets.py
   python -m backend.pipeline.ingest
   python -m scripts.train_and_eval   # Optional: fine-tunes MiniLM & prints Precision@5 / MRR
   python -m scripts.build_index      # Exports ONNX INT8 model, builds index, benchmarks p95
   ```
4. Start FastAPI (serves both API and `frontend/` UI at `http://127.0.0.1:8000`):
   ```bash
   uvicorn backend.app.main:app --reload
   ```

---

## 2. Full Stack via Docker Compose (MySQL 8 + MongoDB 7 + FastAPI + Nginx)
1. Build and start all services:
   ```bash
   docker compose up -d --build
   ```
2. Run ingestion and index building inside the `backend` container:
   ```bash
   docker compose exec backend python scripts/download_datasets.py
   docker compose exec backend python -m backend.pipeline.ingest
   docker compose exec backend python -m scripts.build_index
   ```
3. Open `http://localhost:8080` for the Nginx-served UI (proxied to `backend:8000`).

---

## 3. Production Cloud Deployment (Railway + MongoDB Atlas + Vercel)

### A. MongoDB Atlas Setup
1. Create a free M0 cluster on [MongoDB Atlas](https://www.mongodb.com/atlas).
2. Create a database user (`nlp_user`) with read/write access to `nlp_platform`.
3. Under **Network Access**, allow Railway's outbound IPs (or `0.0.0.0/0` with strong credentials + TLS).
4. Copy the SRV connection string (`mongodb+srv://nlp_user:<password>@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority`).

### B. Backend + MySQL on Railway
1. Create a new Railway project and provision a **MySQL** plugin.
2. Deploy this repository as a **Web Service** using `railway.json` and `Dockerfile`.
3. Set the following **Environment Variables** in Railway:
   - `APP_ENV=production`
   - `USE_SQLITE_FALLBACK=false`
   - `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE` (from Railway MySQL plugin variables)
   - `USE_MONGO_FALLBACK=false`
   - `MONGODB_URI` (from MongoDB Atlas)
   - `MONGODB_DATABASE=nlp_platform`
   - `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`
   - `USE_ONNX=true`
4. Railway automatically terminates **HTTPS/TLS** at the edge. After the first deploy, run the one-time ingestion & index build via `railway run`:
   ```bash
   railway run python scripts/download_datasets.py
   railway run python -m backend.pipeline.ingest
   railway run python -m scripts.build_index
   ```

### C. Frontend on Vercel
1. Connect the GitHub repository to [Vercel](https://vercel.com) (it will auto-detect `vercel.json`).
2. In `frontend/index.html` (or via a small Vercel build script / `<script>window.API_BASE_URL="https://<your-railway-app>.up.railway.app";</script>`), point `API_BASE_URL` to your Railway HTTPS backend URL.
3. Deploy — Vercel provides automatic HTTPS.
