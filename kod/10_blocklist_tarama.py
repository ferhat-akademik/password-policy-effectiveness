"""
10_blocklist_tarama.py — Kara-liste boyutu parametrik taraması.

NIST tarzı politikada (uzunluk>=8 + kara-liste) kara-liste boyutu N
değiştikçe uyum oranı, yaygın parola engelleme oranı ve artık tahmin oranı nasıl değişir.
Kara-liste = en yaygın N parola (popülerlik rütbesi <= N). "Çok yaygın" eşiği = rütbe <= 1.000.000.

Çıktı: sonuclar/blocklist_tarama.csv, sonuclar/fig_blocklist_tarama.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
YAYGIN_N = 1_000_000
N_LISTE = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]


def main():
    pol = pd.read_csv(VERI / "politika_ornek.csv")
    pol["password"] = pol["password"].astype(str)
    uz = pol["password"].str.len().to_numpy()
    rutbe = pol["rutbe"].to_numpy()
    yaygin = rutbe <= YAYGIN_N
    n = len(pol)
    print(f"Örnek: {n:,} | yaygın oran: {yaygin.mean():.4f}")

    satir = []
    for N in N_LISTE:
        bloklu = rutbe <= N
        gecer = (uz >= 8) & (~bloklu)          # P2(N): uzunluk>=8 ve kara-listede değil
        uyum = float(gecer.mean())
        engelleme = float((~gecer[yaygin]).mean()) if yaygin.any() else 0.0
        artik = float(yaygin[gecer].mean()) if gecer.any() else 0.0
        satir.append({
            "kara_liste_boyutu": N,
            "uyum_orani": round(uyum, 4),
            "yaygin_engelleme_orani": round(engelleme, 4),
            "artik_tahmin_orani": round(artik, 4),
            "gecen_parola": int(gecer.sum()),
        })
        print(f"  N={N:>9,}: uyum={uyum:.4f}  engelleme={engelleme:.4f}  artik={artik:.4f}")
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "blocklist_tarama.csv", index=False)

    # Figür: uyum ve engelleme, kara-liste boyutuna göre (log-x)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = df["kara_liste_boyutu"]
    ax.plot(x, df["uyum_orani"] * 100, "o-", color="#2c7fb8", lw=2, label="Uyum oranı (kullanılabilirlik)")
    ax.plot(x, df["yaygin_engelleme_orani"] * 100, "s-", color="#d95f0e", lw=2, label="Yaygın parola engelleme (güvenlik)")
    ax.plot(x, df["artik_tahmin_orani"] * 100, "^--", color="#636363", lw=1.5, label="Artık tahmin edilebilirlik")
    ax.set_xscale("log")
    ax.set_xlabel("Kara-liste boyutu (en yaygın N parola, log ölçek)")
    ax.set_ylabel("Yüzde (%)")
    ax.set_title("Kara-liste Boyutunun Kullanılabilirlik ve Güvenliğe Etkisi (P2)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    for xi, e in zip(x, df["yaygin_engelleme_orani"]):
        ax.annotate(f"{e*100:.0f}", (xi, e * 100 + 2), ha="center", fontsize=8, color="#d95f0e")
    fig.tight_layout()
    fig.savefig(SONUC / "fig_blocklist_tarama.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\n=== blocklist_tarama.csv ===")
    print(df.to_string(index=False))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
