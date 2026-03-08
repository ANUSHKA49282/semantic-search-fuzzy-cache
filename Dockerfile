FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install fastapi uvicorn numpy pandas scikit-learn scikit-fuzzy faiss-cpu

RUN pip install sentence-transformers --no-cache-dir

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]