# Streamlit aracını Cloud Run üzerinde çalıştırmak için konteyner.
# Yalnızca çalışma zamanında gereken dosyalar kopyalanır (büyük RF modeli ve ham veri hariç).
FROM python:3.12-slim

WORKDIR /app

# Bağımlılıklar (çalışma zamanı alt kümesi)
COPY web/requirements.txt /app/web/requirements.txt
RUN pip install --no-cache-dir -r /app/web/requirements.txt

# Uygulama dosyaları (klasör yapısı app.py'nin beklediği gibi korunur)
COPY kod/ortak.py /app/kod/ortak.py
COPY kod/data/blocklist_top10k.txt /app/kod/data/blocklist_top10k.txt
COPY model/tfidf_pipeline.pkl /app/model/tfidf_pipeline.pkl
COPY model/best_model.txt /app/model/best_model.txt
COPY sonuclar /app/sonuclar
COPY web/app.py /app/web/app.py

ENV PORT=8080
EXPOSE 8080

# Cloud Run $PORT sağlar; kabuk biçimi değişkeni genişletir.
CMD streamlit run web/app.py \
    --server.port $PORT \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false
