"""
07_shap.py — SHAP ile açıklanabilirlik analizi.

Öznitelik tabanlı Rastgele Orman modelinde (model/oznitelik_rf.pkl) SHAP TreeExplainer
ile birey-tahmin düzeyinde öznitelik katkıları hesaplanır. Gini öneminden (Şekil 8) farklı
olarak SHAP, her özniteliğin tahmini hangi yönde (zayıf/güçlü) ittiğini gösterir.

Çıktılar:
  sonuclar/fig_shap_ozet.png  (Güçlü sınıfı için beeswarm)
  sonuclar/fig_shap_sinif.png (sınıf bazında ortalama |SHAP| bar)
  sonuclar/shap_onem.csv
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import ortak

KOD = Path(__file__).resolve().parent
SONUC = KOD.parent / "sonuclar"
MODEL = KOD.parent / "model"
SINIF = ["Zayıf", "Orta", "Güçlü"]
N = 2500


def main():
    rf = joblib.load(MODEL / "oznitelik_rf.pkl")
    df = pd.read_csv(KOD / "data" / "ml_veri.csv")
    X = df[ortak.OZNITELIK_ADLARI].sample(n=min(N, len(df)), random_state=ortak.SEED).reset_index(drop=True)

    print("SHAP degerleri hesaplaniyor ...")
    explainer = shap.TreeExplainer(rf)
    sv = np.array(explainer.shap_values(X))
    nC = len(SINIF)
    # Sekil tespiti: (sinif, n, feat) veya (n, feat, sinif)
    if sv.ndim == 3 and sv.shape[0] == nC:
        per_class = [sv[k] for k in range(nC)]
    elif sv.ndim == 3 and sv.shape[2] == nC:
        per_class = [sv[:, :, k] for k in range(nC)]
    else:
        per_class = [sv]
    guclu = per_class[2] if len(per_class) >= 3 else per_class[-1]

    # --- 1) Beeswarm: Güçlü sınıfına katkı ---
    plt.figure()
    shap.summary_plot(guclu, X, feature_names=ortak.OZNITELIK_ADLARI, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP — Özniteliklerin 'Güçlü' Sınıfına Katkısı", fontsize=12)
    fig.set_size_inches(8, 5.2)
    fig.tight_layout()
    fig.savefig(SONUC / "fig_shap_ozet.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  + fig_shap_ozet.png")

    # --- 2) Sınıf bazında ortalama |SHAP| bar ---
    onem = pd.DataFrame({"oznitelik": ortak.OZNITELIK_ADLARI})
    for k in range(min(nC, len(per_class))):
        onem[SINIF[k]] = np.abs(per_class[k]).mean(axis=0)
    onem["toplam"] = onem[[c for c in SINIF if c in onem.columns]].sum(axis=1)
    onem = onem.sort_values("toplam", ascending=False).reset_index(drop=True)
    onem.round(4).to_csv(SONUC / "shap_onem.csv", index=False)

    top = onem.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    sol = np.zeros(len(top))
    renk = {"Zayıf": "#ef4444", "Orta": "#f59e0b", "Güçlü": "#22c55e"}
    for c in SINIF:
        if c in top.columns:
            ax.barh(top["oznitelik"], top[c], left=sol, label=c, color=renk[c])
            sol = sol + top[c].values
    ax.set_xlabel("Ortalama |SHAP| (sınıf katkıları yığılı)")
    ax.set_title("SHAP — Sınıf Bazında Öznitelik Önemi (en etkili 12)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SONUC / "fig_shap_sinif.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  + fig_shap_sinif.png")

    print("\n=== SHAP onem (ilk 8) ===")
    print(onem.head(8).to_string(index=False))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
