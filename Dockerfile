FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces 要求监听 7860 端口
EXPOSE 7860

CMD ["python", "app.py"]
