"""
05_llm_gemini.py — Büyük dil modeli (Gemini) ile parola gücü karşılaştırması.

Tutulan dengeli bir parola örneklemi (sınıf başına N_SINIF) üç tahminciyle değerlendirilir:
  - zxcvbn etiketi (yer gerçeği / referans)
  - bizim en iyi ML modelimiz (tfidf_pipeline)
  - Gemini (sıfır-atış / zero-shot)

Gemini ve ML modelinin referansa göre doğruluğu, ikili uyumları ve Cohen kappa değerleri
hesaplanır. Ham Gemini yanıtları önbelleğe alınır (yeniden üretim için).

API anahtarı: ortam değişkeni GEMINI_API_KEY veya kod/.env dosyasından okunur.

Çıktılar:
  sonuclar/llm_raw.jsonl, sonuclar/pred_llm.csv, sonuclar/llm_metrics.csv,
  sonuclar/fig_model_vs_llm.png
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
MODEL = KOD.parent / "model"

N_SINIF = 150            # sınıf başına örnek (3 sınıf -> ~450 çağrı)
ORNEK_SEED = 123        # eğitim tohumundan farklı
SINIF_AD = ["zayif", "orta", "guclu"]
MODELLER = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]

PROMPT = (
    "Bir parolanın gücünü değerlendiriyorsun. Aşağıdaki parolayı yalnızca tek kelimeyle "
    "sınıflandır: zayif, orta veya guclu. Başka hiçbir şey yazma.\nParola: {pw}\nYanıt:"
)


def api_key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k.strip()
    env = KOD / ".env"
    if env.exists():
        for satir in env.read_text(encoding="utf-8").splitlines():
            if satir.strip().startswith("GEMINI_API_KEY"):
                return satir.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY bulunamadi. kod/.env icine 'GEMINI_API_KEY=...' ekleyin.")


def yanit_to_etiket(metin: str):
    m = (metin or "").lower()
    # Turkce karakter normalizasyonu
    m = m.replace("ı", "i").replace("ü", "u").replace("ğ", "g").replace("ç", "c").replace("ş", "s").replace("ö", "o")
    if "guclu" in m:
        return 2
    if "orta" in m:
        return 1
    if "zayif" in m or "zayi" in m:
        return 0
    return None  # cozumlenemedi (abstain)


def main() -> None:
    from google import genai

    df = pd.read_csv(VERI / "ml_veri.csv")
    df["password"] = df["password"].astype(str)
    # Dengeli ornek (sinif basina N_SINIF)
    ornek = df.groupby("etiket", group_keys=False).sample(n=N_SINIF, random_state=ORNEK_SEED).reset_index(drop=True)
    print(f"Ornek: {len(ornek)} parola ({N_SINIF}/sinif)")

    pipe = joblib.load(MODEL / "tfidf_pipeline.pkl")
    ml_pred = pipe.predict(ornek["password"].tolist())

    client = genai.Client(api_key=api_key())
    aktif_model = None
    for m in MODELLER:  # ilk calisan modeli sec
        try:
            client.models.generate_content(model=m, contents="test")
            aktif_model = m
            break
        except Exception as e:
            print(f"  {m} kullanilamadi ({str(e)[:60]})")
    if aktif_model is None:
        raise SystemExit("Hicbir Gemini modeli calismadi.")
    print(f"Aktif model: {aktif_model}")

    raw_path = SONUC / "llm_raw.jsonl"
    onbellek = {}
    if raw_path.exists():
        for satir in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(satir)
                onbellek[o["password"]] = o["yanit"]
            except Exception:
                pass

    gemini_pred, ham_kayit = [], []
    for i, pw in enumerate(ornek["password"].tolist()):
        if pw in onbellek:
            yanit = onbellek[pw]
        else:
            yanit = ""
            for deneme in range(3):
                try:
                    r = client.models.generate_content(model=aktif_model, contents=PROMPT.format(pw=pw))
                    yanit = (r.text or "").strip()
                    break
                except Exception:
                    time.sleep(1.5 * (deneme + 1))
            time.sleep(0.12)
        gemini_pred.append(yanit_to_etiket(yanit))
        ham_kayit.append({"password": pw, "yanit": yanit})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(ornek)}")

    raw_path.write_text("\n".join(json.dumps(k, ensure_ascii=False) for k in ham_kayit), encoding="utf-8")

    gt = ornek["etiket"].to_numpy()
    gem = np.array([g if g is not None else -1 for g in gemini_pred])
    gecerli = gem >= 0  # abstain olmayanlar
    abstain_orani = float((~gecerli).mean())

    pred_df = pd.DataFrame({
        "password": ornek["password"], "yer_gercegi": gt,
        "ml_tahmin": ml_pred, "gemini_tahmin": gem,
    })
    pred_df.to_csv(SONUC / "pred_llm.csv", index=False)

    # Metrikler (yer gercegi = zxcvbn)
    ml_acc = accuracy_score(gt, ml_pred)
    gem_acc = accuracy_score(gt[gecerli], gem[gecerli]) if gecerli.any() else 0.0
    uyum_ml_gem = accuracy_score(ml_pred[gecerli], gem[gecerli]) if gecerli.any() else 0.0
    kappa_gem_gt = cohen_kappa_score(gt[gecerli], gem[gecerli]) if gecerli.any() else 0.0
    kappa_ml_gt = cohen_kappa_score(gt, ml_pred)
    kappa_ml_gem = cohen_kappa_score(ml_pred[gecerli], gem[gecerli]) if gecerli.any() else 0.0

    metr = pd.DataFrame([
        {"karsilastirma": "ML modeli vs zxcvbn (referans)", "dogruluk": round(ml_acc, 4), "kappa": round(kappa_ml_gt, 4)},
        {"karsilastirma": "Gemini vs zxcvbn (referans)", "dogruluk": round(gem_acc, 4), "kappa": round(kappa_gem_gt, 4)},
        {"karsilastirma": "Gemini vs ML modeli (uyum)", "dogruluk": round(uyum_ml_gem, 4), "kappa": round(kappa_ml_gem, 4)},
    ])
    metr.to_csv(SONUC / "llm_metrics.csv", index=False)

    ozet = {
        "aktif_model": aktif_model, "ornek_n": int(len(ornek)), "sinif_basina": N_SINIF,
        "abstain_orani": round(abstain_orani, 4),
        "ml_dogruluk": round(ml_acc, 4), "gemini_dogruluk": round(gem_acc, 4),
        "gemini_ml_uyum": round(uyum_ml_gem, 4),
    }
    (SONUC / "llm_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Figur: dogruluk karsilastirmasi + Gemini karisiklik ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.bar(["ML modeli", "Gemini"], [ml_acc * 100, gem_acc * 100], color=["#31a354", "#8856a7"])
    ax1.set_ylabel("zxcvbn referansına göre doğruluk (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("ML Modeli ve Gemini Karşılaştırması")
    for i, v in enumerate([ml_acc, gem_acc]):
        ax1.text(i, v * 100 + 1, f"%{v*100:.1f}", ha="center")
    if gecerli.any():
        cm = confusion_matrix(gt[gecerli], gem[gecerli], labels=[0, 1, 2])
        cmn = cm.astype(float) / np.clip(cm.sum(1, keepdims=True), 1, None)
        im = ax2.imshow(cmn, cmap="Purples", vmin=0, vmax=1)
        ax2.set_xticks(range(3)); ax2.set_xticklabels(["Zayıf", "Orta", "Güçlü"])
        ax2.set_yticks(range(3)); ax2.set_yticklabels(["Zayıf", "Orta", "Güçlü"])
        ax2.set_xlabel("Gemini tahmini"); ax2.set_ylabel("zxcvbn (referans)")
        ax2.set_title("Gemini Karışıklık Matrisi")
        for i in range(3):
            for j in range(3):
                ax2.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                         color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(SONUC / "fig_model_vs_llm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n=== LLM METRIKLERI ===")
    print(metr.to_string(index=False))
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
