#!/usr/bin/env bash
# Streamlit aracını Google Cloud Run'a dağıtır ve (opsiyonel) Firebase Hosting'i bağlar.
#
# Kullanım:
#   export GEMINI_API_KEY=AQ....            # (opsiyonel) LLM sekmesi için
#   ./web/deploy.sh <GCP_PROJECT_ID> [REGION]
#
# Ön koşullar (bir kez):
#   gcloud auth login
#   gcloud auth application-default login
#   gcloud services enable run.googleapis.com cloudbuild.googleapis.com
#   firebase login        # (yalnızca Firebase Hosting kullanılacaksa)
set -euo pipefail

PROJECT_ID="${1:?Kullanim: ./web/deploy.sh <GCP_PROJECT_ID> [REGION]}"
REGION="${2:-europe-west1}"
SERVICE="parola-politika-analizi"

echo "==> Proje: $PROJECT_ID | Bolge: $REGION | Servis: $SERVICE"
gcloud config set project "$PROJECT_ID"

# Anahtar ortam degiskeninde yoksa yerel kod/.env'den oku (depoya/imaja gitmez)
if [ -z "${GEMINI_API_KEY:-}" ] && [ -f kod/.env ]; then
  GEMINI_API_KEY="$(grep '^GEMINI_API_KEY' kod/.env | head -1 | cut -d= -f2- | tr -d ' "'"'"'')"
fi

# API anahtarı (varsa) Secret Manager'a stdin ile yazılır — komut satırında görünmez.
SECRET_FLAG=""
if [ -n "${GEMINI_API_KEY:-}" ]; then
  echo "==> GEMINI_API_KEY Secret Manager'a yaziliyor (gemini-api-key)"
  gcloud services enable secretmanager.googleapis.com --quiet || true
  if gcloud secrets describe gemini-api-key >/dev/null 2>&1; then
    printf '%s' "$GEMINI_API_KEY" | gcloud secrets versions add gemini-api-key --data-file=-
  else
    printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=- --replication-policy=automatic
  fi
  PROJ_NUM=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
  gcloud secrets add-iam-policy-binding gemini-api-key \
    --member="serviceAccount:${PROJ_NUM}-compute@developer.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor" --quiet || true
  SECRET_FLAG="--set-secrets=GEMINI_API_KEY=gemini-api-key:latest"
fi

# Cloud Run'a kaynak tabanlı dağıtım (kök Dockerfile kullanılır)
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --memory 1Gi \
  --cpu 1 \
  --timeout 600 \
  --quiet \
  ${SECRET_FLAG}

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')
echo "==> Cloud Run URL: $URL"
echo "    Uygulamayı doğrudan bu URL üzerinden kullanabilirsiniz."

# Opsiyonel: Firebase Hosting (Cloud Run'a yönlendirme firebase.json'da tanımlı)
if command -v firebase >/dev/null 2>&1; then
  echo "==> Firebase Hosting dağıtılıyor (firebase.json -> Cloud Run rewrite)"
  firebase deploy --only hosting --project "$PROJECT_ID" || \
    echo "    [uyari] Firebase deploy atlandi/başarısız. Cloud Run URL'sini doğrudan kullanın."
fi
