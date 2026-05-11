FROM python:3.11-slim

WORKDIR /app

# 系统依赖（lxml, psycopg 编译可能需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*

# 优先复制 requirements 以利用 docker 层缓存
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 复制代码
COPY src /app/src
COPY frontend /app/frontend
COPY scripts /app/scripts
COPY eval /app/eval

EXPOSE 8770

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8770", "--proxy-headers"]
