FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pkg=xgboost; if [ "$(uname -m)" = x86_64 ]; then pkg=xgboost-cpu; fi; pip install --no-cache-dir "$pkg"==3.0.4 numpy==2.2.6 fastapi==0.116.1 uvicorn==0.35.0 'pydantic>=2.10,<3'
COPY api.py .
COPY bundle/model.ubj bundle/metadata.json ./bundle/
USER 10001
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
