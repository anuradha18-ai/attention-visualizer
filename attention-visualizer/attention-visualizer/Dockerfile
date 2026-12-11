FROM python:3.11-slim
WORKDIR /srv
# CPU-only PyTorch keeps the image small (~200 MB instead of several GB).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY nmt ./nmt
COPY app ./app
COPY checkpoints ./checkpoints
ENV PORT=8000
EXPOSE 8000
CMD gunicorn app.server:app --workers 1 --threads 4 --timeout 60 --bind 0.0.0.0:${PORT}
