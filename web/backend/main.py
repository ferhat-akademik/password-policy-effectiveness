"""
main.py — Parola Politikası Analiz Aracı API (FastAPI, Cloud Run).

POST /analiz  {"parola": "..."}  ->  ML güç tahmini, entropi, kırılma süresi,
P1-P5 politika uyumu, kara-liste kontrolü, öneriler ve Gemini (LLM) karşılaştırması.

Statik arayüz (Firebase Hosting) bu API'yi /analiz yoluna çağırır. Websocket yoktur;
bu yüzden Firebase Hosting rewrite ile sorunsuz çalışır.

Çalışma zamanı dosyaları (Dockerfile ile aynı dizine kopyalanır):
  ortak.py, model/tfidf_pipeline.pkl, data/blocklist_top10k.txt
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import ortak

BURASI = Path(__file__).resolve().parent
SINIF = {0: "Zayıf", 1: "Orta", 2: "Güçlü"}

app = FastAPI(title="Parola Politikası Analiz API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PIPE = joblib.load(BURASI / "model" / "tfidf_pipeline.pkl")
BL = {s.strip().lower() for s in (BURASI / "data" / "blocklist_top10k.txt")
      .read_text(encoding="utf-8").splitlines() if s.strip()}


def _api_key():
    return (os.environ.get("GEMINI_API_KEY") or "").strip() or None


def _zxcvbn(pw):
    """(skor, yavas_sn[bcrypt 1e4/s], hizli_sn[GPU 1e10/s]) döndürür."""
    try:
        from zxcvbn import zxcvbn
        z = zxcvbn(pw)
        cts = z["crack_times_seconds"]
        return (int(z["score"]),
                float(cts["offline_slow_hashing_1e4_per_second"]),
                float(cts["offline_fast_hashing_1e10_per_second"]))
    except Exception:
        return None, None, None


def _gemini(pw):
    key = _api_key()
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = ("Bir parolanın gücünü değerlendiriyorsun. Aşağıdaki parolayı yalnızca tek "
                  "kelimeyle sınıflandır: zayif, orta veya guclu. Başka hiçbir şey yazma.\n"
                  f"Parola: {pw}\nYanıt:")
        for m in ("gemini-flash-latest", "gemini-2.5-flash"):
            try:
                r = client.models.generate_content(model=m, contents=prompt)
                ham = (r.text or "").strip()
                low = ham.lower().replace("ı", "i").replace("ü", "u").replace("ç", "c").replace("ş", "s").replace("ğ", "g")
                et = "Güçlü" if "guclu" in low else ("Orta" if "orta" in low else ("Zayıf" if "zayif" in low or "zayi" in low else "—"))
                return {"etiket": et, "ham": ham}
            except Exception:
                continue
    except Exception:
        return None
    return None


class Istek(BaseModel):
    parola: str


@app.get("/saglik")
def saglik():
    return {"durum": "calisiyor", "model_sinif": list(SINIF.values())}


@app.post("/analiz")
def analiz(istek: Istek):
    pw = istek.parola or ""
    et = int(PIPE.predict([pw])[0])
    proba = [float(x) for x in PIPE.predict_proba([pw])[0]]
    sh, ide = ortak.shannon_entropi(pw), ortak.ideal_entropi(pw)
    skor, kt_yavas, kt_hizli = _zxcvbn(pw)
    if kt_yavas is None:
        tah = ortak.entropi_to_tahmin(ide)
        kt_yavas = ortak.kirilma_suresi_sn(tah, ortak.HIZ_SENARYO["cevrimdisi_bcrypt"])
        kt_hizli = ortak.kirilma_suresi_sn(tah, ortak.HIZ_SENARYO["cevrimdisi_hizli"])
    uy = ortak.politika_uyum(pw, BL)
    politikalar = [{"kod": k, "ad": ad, "uygun": bool(uy[k])} for k, ad, _ in ortak.POLITIKALAR]

    oneriler = []
    if len(pw) < 12:
        oneriler.append("Uzunluğu en az 12 karaktere çıkarın (gücü en çok artıran etken).")
    if ortak.kullanilan_sinif_sayisi(pw) < 3:
        oneriler.append("Büyük/küçük harf, rakam ve sembolleri karıştırın.")
    if ortak.ardisik_var(pw) or ortak.tekrar_var(pw) or ortak.klavye_yuruyusu_var(pw):
        oneriler.append("123, aaa, qwerty gibi tahmin edilebilir örüntülerden kaçının.")
    if ortak.yil_var(pw):
        oneriler.append("Doğum yılı / tarih gibi kişisel bilgileri kullanmayın.")

    return {
        "uzunluk": len(pw),
        "ml": {"etiket": SINIF[et], "etiket_idx": et, "olasilik": round(proba[et], 4), "dagilim": [round(p, 4) for p in proba]},
        "zxcvbn_skor": skor,
        "entropi": {"shannon": round(sh, 1), "ideal": round(ide, 1)},
        "kirilma": {
            "yavas_sn": kt_yavas, "yavas": ortak.sure_okunabilir(kt_yavas),
            "hizli_sn": kt_hizli, "hizli": ortak.sure_okunabilir(kt_hizli),
        },
        "politikalar": politikalar,
        "blocklist": pw.lower() in BL,
        "oneriler": oneriler,
        "gemini": _gemini(pw),
    }
