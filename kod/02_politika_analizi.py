"""
02_politika_analizi.py — Parola politikalarının etkinlik analizi.

500.000 parolalık tekdüze RockYou örneklemi üzerinde her politika için (P1-P5):
  - uyum orani         : politikayı sağlayan parolaların oranı
  - artik tahmin orani : politikayı SAĞLAYAN parolalar içinde hâlâ "çok yaygın"
                         (popülerlik rütbesi <= YAYGIN_N) olanların oranı
  - medyan/ortalama ideal entropi (bit)
  - medyan tahmini kırılma süresi (çevrimdışı hızlı senaryo)

Ana fikir: kompozisyon kuralları (P1), kara-liste tabanlı (NIST, P2/P4) politikalardan
daha düşük etkinlik gösterir; çok sayıda yaygın parolayı geçirmeye devam eder.

Çıktılar:
  sonuclar/politika_ozet.csv, sonuclar/politika_dagilim.csv,
  sonuclar/genel_istatistik.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"

YAYGIN_N = 1_000_000          # "cok yaygin" esigi
DAGILIM_ORNEK_N = 60_000      # figurler icin alt-orneklem


def main() -> None:
    pol = pd.read_csv(VERI / "politika_ornek.csv")
    pol["password"] = pol["password"].astype(str)
    blocklist = {s.strip().lower() for s in
                 (VERI / "blocklist_top10k.txt").read_text(encoding="utf-8").splitlines() if s.strip()}
    n = len(pol)
    print(f"Ornek boyutu: {n:,}")

    # Parola basina ozellikler (gerekli olanlar)
    pwlist = pol["password"].tolist()
    rutbe = pol["rutbe"].to_numpy()

    uzunluk = np.array([len(p) for p in pwlist])
    sinif_sayisi = np.array([ortak.kullanilan_sinif_sayisi(p) for p in pwlist])
    ideal_ent = np.array([ortak.ideal_entropi(p) for p in pwlist])
    shannon_ent = np.array([ortak.shannon_entropi(p) for p in pwlist])
    bloklu = np.array([p.lower() in blocklist for p in pwlist])
    yaygin = rutbe <= YAYGIN_N  # tahmin edilebilir (cok yaygin)

    # Politika maskeleri (vektorize, ortak.py tanimlariyla ayni mantik)
    P = {
        "P1": (uzunluk >= 8) & (sinif_sayisi >= 3),
        "P2": (uzunluk >= 8) & (~bloklu),
        "P3": (uzunluk >= 12),
        "P4": (uzunluk >= 12) & (sinif_sayisi == 4) & (~bloklu),
        "P5": (uzunluk >= 6),
    }
    politika_ad = {kod: ad for kod, ad, _ in ortak.POLITIKALAR}

    # Kirilma suresi (cevrimdisi hizli) — kaba kuvvet, ideal entropi tabanli
    hiz = ortak.VARSAYILAN_HIZ
    tahmin = np.power(2.0, np.minimum(ideal_ent, 200))
    kirilma_sn = (tahmin / 2.0) / hiz

    # --- Politika ozet tablosu ---
    satirlar = []
    for kod, maske in P.items():
        gecen = int(maske.sum())
        uyum = gecen / n
        # Yaygin (tehlikeli) parolalari engelleme orani = korumacilik gucu
        yaygin_engelleme = float((~maske[yaygin]).mean()) if yaygin.sum() > 0 else 0.0
        if gecen > 0:
            artik = float(yaygin[maske].mean())
            med_ent = float(np.median(ideal_ent[maske]))
            ort_ent = float(ideal_ent[maske].mean())
            med_kir = float(np.median(kirilma_sn[maske]))
        else:
            artik = med_ent = ort_ent = med_kir = 0.0
        satirlar.append({
            "politika": kod,
            "aciklama": politika_ad[kod],
            "uyum_orani": round(uyum, 4),
            "yaygin_engelleme_orani": round(yaygin_engelleme, 4),
            "artik_tahmin_orani": round(artik, 4),
            "medyan_ideal_entropi": round(med_ent, 4),
            "ortalama_ideal_entropi": round(ort_ent, 4),
            "medyan_kirilma_sn": med_kir,
            "medyan_kirilma_okunabilir": ortak.sure_okunabilir(med_kir),
            "gecen_parola": gecen,
        })
    ozet = pd.DataFrame(satirlar)
    ozet.to_csv(SONUC / "politika_ozet.csv", index=False)

    # --- Figurler icin dagilim alt-ornegi ---
    rng = np.random.default_rng(ortak.SEED)
    sec = rng.choice(n, size=min(DAGILIM_ORNEK_N, n), replace=False)
    dag = pd.DataFrame({
        "ideal_entropi": ideal_ent[sec],
        "shannon_entropi": shannon_ent[sec],
        "uzunluk": uzunluk[sec],
        "kirilma_sn": kirilma_sn[sec],
        "kirilma_log10_sn": np.log10(np.clip(kirilma_sn[sec], 1e-3, None)),
        "yaygin": yaygin[sec],
    })
    for kod, maske in P.items():
        dag[kod] = maske[sec]
    dag.to_csv(SONUC / "politika_dagilim.csv", index=False)

    # --- Genel istatistikler ---
    genel = {
        "ornek_n": n,
        "yaygin_esik_n": YAYGIN_N,
        "genel_yaygin_orani": round(float(yaygin.mean()), 4),
        "ortalama_uzunluk": round(float(uzunluk.mean()), 4),
        "medyan_uzunluk": int(np.median(uzunluk)),
        "uzunluk_8_alti_orani": round(float((uzunluk < 8).mean()), 4),
        "uzunluk_12_ustu_orani": round(float((uzunluk >= 12).mean()), 4),
        "sadece_rakam_orani": round(float(np.mean([p.isdigit() for p in pwlist])), 4),
        "tek_sinif_orani": round(float((sinif_sayisi == 1).mean()), 4),
        "ortalama_ideal_entropi": round(float(ideal_ent.mean()), 4),
        "medyan_ideal_entropi": round(float(np.median(ideal_ent)), 4),
    }
    (SONUC / "genel_istatistik.json").write_text(
        json.dumps(genel, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== POLITIKA OZETI ===")
    print(ozet.to_string(index=False))
    print("\n=== GENEL ISTATISTIK ===")
    print(json.dumps(genel, ensure_ascii=False, indent=2))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
