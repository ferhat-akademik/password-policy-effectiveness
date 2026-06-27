"""
12_llm_ablasyon.py — Gemini sıfır-atış istem (prompt) ablasyonu.

Gemini'nin "aşırı temkinli" (güçlü parolaları zayıf işaretleme)
bulgusunun tek bir isteme bağlı olup olmadığını sınamak için beş farklı istem
varyasyonu aynı dengeli alt küme (sınıf başına N_SINIF, toplam 3·N_SINIF parola)
üzerinde değerlendirilir:

  V1 minimal      : özgün kısa istem
  V2 tanimli      : zayıf/orta/güçlü ölçütleri istem içinde tanımlanır
  V3 az-atis      : her sınıftan birer örnek verilir (few-shot)
  V4 ingilizce    : aynı görev İngilizce istemle
  V5 adim-adim    : önce uzunluk/çeşitlilik/örüntü değerlendirilir, sonra etiket

Her varyasyon için referansa (zxcvbn) göre doğruluk, Cohen kappa, çözümlenemez oran
ve "aşırı temkinlilik" göstergesi (gerçekte güçlü olanların zayıf işaretlenme oranı)
hesaplanır.

API anahtarı: kod/.env (GEMINI_API_KEY). Yanıtlar önbelleğe alınır.

Çıktılar: sonuclar/llm_ablasyon.csv, sonuclar/llm_ablasyon_raw.jsonl,
          sonuclar/fig_llm_ablasyon.png
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
DPI = 300

N_SINIF = 30            # ablasyon için sınıf başına örnek (3·30=90 parola/varyasyon)
ISCI = 6                # eşzamanlı API isteği sayısı
ORNEK_SEED = 123
SINIF_AD = ["zayif", "orta", "guclu"]
MODELLER = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash"]

ISTEMLER = {
    "V1 minimal": (
        "Bir parolanın gücünü değerlendiriyorsun. Aşağıdaki parolayı yalnızca tek kelimeyle "
        "sınıflandır: zayif, orta veya guclu. Başka hiçbir şey yazma.\nParola: {pw}\nYanıt:"),
    "V2 tanimli": (
        "Bir parola gücü değerlendiricisisin. Ölçütler: 'zayif' = kısa, yaygın veya kolay "
        "tahmin edilen; 'orta' = makul ama sözlük kökü ya da öngörülebilir kalıp içeren; "
        "'guclu' = uzun, çeşitli karakterli ve tahmin edilmesi zor. Aşağıdaki parolayı bu "
        "ölçütlere göre tek kelimeyle sınıflandır: zayif, orta veya guclu. Yalnızca etiketi yaz."
        "\nParola: {pw}\nYanıt:"),
    "V3 az-atis": (
        "Parolaları zayif, orta veya guclu olarak sınıflandır. Örnekler:\n"
        "Parola: 123456 -> zayif\nParola: Summer2021 -> orta\n"
        "Parola: Xk9#mL2$pQvR7! -> guclu\n"
        "Şimdi yalnızca tek kelimeyle yanıtla.\nParola: {pw}\nYanıt:"),
    "V4 ingilizce": (
        "You are a password strength rater. Classify the following password with exactly one "
        "word: zayif (weak), orta (medium) or guclu (strong). Output only the single label."
        "\nPassword: {pw}\nAnswer:"),
    "V5 adim-adim": (
        "Bir parolanın gücünü değerlendir. Önce uzunluğu, karakter çeşitliliğini ve yaygın "
        "örüntüleri (sözlük sözcüğü, yıl, klavye dizisi) kısaca düşün; ardından SON SATIRDA "
        "yalnızca şu üç etiketten birini yaz: zayif, orta veya guclu.\nParola: {pw}"),
}


def api_key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k.strip()
    env = KOD / ".env"
    for satir in env.read_text(encoding="utf-8").splitlines():
        if satir.strip().startswith("GEMINI_API_KEY"):
            return satir.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY bulunamadi.")


def yanit_to_etiket(metin: str):
    m = (metin or "").lower()
    m = (m.replace("ı", "i").replace("ü", "u").replace("ğ", "g")
         .replace("ç", "c").replace("ş", "s").replace("ö", "o"))
    # adım-adım istemde son satıra bak
    son = m.strip().splitlines()[-1] if m.strip() else ""
    for kaynak in (son, m):
        if "guclu" in kaynak or "strong" in kaynak:
            return 2
        if "orta" in kaynak or "medium" in kaynak:
            return 1
        if "zayif" in kaynak or "zayi" in kaynak or "weak" in kaynak:
            return 0
    return None


def main() -> None:
    from google import genai

    df = pd.read_csv(VERI / "ml_veri.csv")
    df["password"] = df["password"].astype(str)
    ornek = df.groupby("etiket", group_keys=False).sample(
        n=N_SINIF, random_state=ORNEK_SEED).reset_index(drop=True)
    parolalar = ornek["password"].tolist()
    gt = ornek["etiket"].to_numpy()
    print(f"Ablasyon örneği: {len(ornek)} parola ({N_SINIF}/sınıf)")

    client = genai.Client(api_key=api_key())
    aktif = None
    for m in MODELLER:
        try:
            client.models.generate_content(model=m, contents="test")
            aktif = m; break
        except Exception as e:
            print(f"  {m} kullanilamadi ({str(e)[:50]})")
    if aktif is None:
        raise SystemExit("Hicbir Gemini modeli calismadi.")
    print(f"Aktif model: {aktif}")

    raw_path = SONUC / "llm_ablasyon_raw.jsonl"
    onbellek = {}
    if raw_path.exists():
        for satir in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(satir)
                onbellek[(o["varyasyon"], o["password"])] = o["yanit"]
            except Exception:
                pass

    def cagir(ad, sablon, pw):
        anahtar = (ad, pw)
        if anahtar in onbellek:
            return onbellek[anahtar]
        yanit = ""
        for deneme in range(3):
            try:
                r = client.models.generate_content(model=aktif, contents=sablon.format(pw=pw))
                yanit = (r.text or "").strip(); break
            except Exception:
                time.sleep(1.5 * (deneme + 1))
        return yanit

    ham, satir_metrik = [], []
    for ad, sablon in ISTEMLER.items():
        with ThreadPoolExecutor(max_workers=ISCI) as ex:
            yanitlar = list(ex.map(lambda pw: cagir(ad, sablon, pw), parolalar))
        tahmin = [yanit_to_etiket(y) for y in yanitlar]
        for pw, y in zip(parolalar, yanitlar):
            ham.append({"varyasyon": ad, "password": pw, "yanit": y})
        # artımlı önbellek: her varyasyondan sonra yaz (yeniden başlatılabilir)
        raw_path.write_text("\n".join(json.dumps(k, ensure_ascii=False) for k in ham), encoding="utf-8")
        print(f"  [{ad}] {len(parolalar)} cagri tamam")
        pred = np.array([t if t is not None else -1 for t in tahmin])
        gecerli = pred >= 0
        acc = accuracy_score(gt[gecerli], pred[gecerli]) if gecerli.any() else 0.0
        kappa = cohen_kappa_score(gt[gecerli], pred[gecerli]) if gecerli.any() and len(set(gt[gecerli])) > 1 else 0.0
        # Aşırı temkinlilik: gerçekte güçlü olanların zayıf işaretlenme oranı
        guclu_maske = (gt == 2) & gecerli
        guclu_zayif = float((pred[guclu_maske] == 0).mean()) if guclu_maske.any() else 0.0
        # Genel "zayıfa kaydırma": tahmin zayıf olanların oranı
        zayif_egilim = float((pred[gecerli] == 0).mean()) if gecerli.any() else 0.0
        satir_metrik.append({
            "varyasyon": ad, "n": int(len(parolalar)),
            "abstain": round(float((~gecerli).mean()), 4),
            "dogruluk": round(acc, 4), "kappa": round(kappa, 4),
            "guclu_zayif_isaretleme": round(guclu_zayif, 4),
            "zayif_tahmin_egilimi": round(zayif_egilim, 4),
        })
        print(f"  {ad:14s} acc={acc:.3f} kappa={kappa:.3f} "
              f"güçlü→zayıf={guclu_zayif:.3f} abstain={(~gecerli).mean():.3f}")

    raw_path.write_text("\n".join(json.dumps(k, ensure_ascii=False) for k in ham), encoding="utf-8")
    met = pd.DataFrame(satir_metrik)
    met.to_csv(SONUC / "llm_ablasyon.csv", index=False)

    # Figür: doğruluk ve aşırı-temkinlilik göstergesi
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(met)); g = 0.38
    ax.bar(x - g / 2, met["dogruluk"] * 100, g, color="#31a354", label="Doğruluk (zxcvbn referansı)")
    ax.bar(x + g / 2, met["guclu_zayif_isaretleme"] * 100, g, color="#8856a7",
           label="Güçlü parolayı zayıf işaretleme")
    ax.set_xticks(x); ax.set_xticklabels(met["varyasyon"], fontsize=9, rotation=15)
    ax.set_ylabel("Yüzde (%)"); ax.set_ylim(0, 100)
    ax.set_title("Gemini İstem Ablasyonu: Doğruluk ve Aşırı Temkinlilik")
    ax.legend(fontsize=9)
    for i, (d, c) in enumerate(zip(met["dogruluk"], met["guclu_zayif_isaretleme"])):
        ax.text(i - g / 2, d * 100 + 1, f"{d*100:.0f}", ha="center", fontsize=8)
        ax.text(i + g / 2, c * 100 + 1, f"{c*100:.0f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(SONUC / "fig_llm_ablasyon.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    print("\n=== ABLASYON ÖZETİ ===")
    print(met.to_string(index=False))
    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
