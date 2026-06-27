"""
04_figurler.py — Tüm figürlerin üretimi.

Girdi: sonuclar/ altındaki CSV/JSON dosyaları.
Çıktı (220 DPI, Türkçe etiketli, sonuclar/ altına):
  fig_politika_uyum.png, fig_politika_artik.png, fig_entropi_dagilim.png,
  fig_kirilma_cdf.png, fig_model_f1.png, fig_confusion.png, fig_roc.png,
  fig_oznitelik_onem.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

KOD = Path(__file__).resolve().parent
SONUC = KOD.parent / "sonuclar"
DPI = 300
SINIF_AD = ["Zayıf", "Orta", "Güçlü"]
RENK = {"uyum": "#2c7fb8", "guvenlik": "#d95f0e", "vurgu": "#31a354", "gri": "#636363"}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(SONUC / ad, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  + {ad}")


def fig_politika_uyum(ozet):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(ozet))
    g = 0.38
    ax.bar(x - g / 2, ozet["uyum_orani"] * 100, g, label="Uyum oranı (kullanılabilirlik)", color=RENK["uyum"])
    ax.bar(x + g / 2, ozet["yaygin_engelleme_orani"] * 100, g, label="Yaygın parola engelleme (güvenlik)", color=RENK["guvenlik"])
    ax.set_xticks(x)
    ax.set_xticklabels(ozet["politika"])
    ax.set_ylabel("Yüzde (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Parola Politikalarında Kullanılabilirlik–Güvenlik Dengesi", pad=32)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0, 1, 0.12), mode="expand",
              ncol=2, frameon=False, fontsize=9)
    for i, (u, e) in enumerate(zip(ozet["uyum_orani"], ozet["yaygin_engelleme_orani"])):
        ax.text(i - g / 2, u * 100 + 1, f"{u*100:.1f}", ha="center", fontsize=8)
        ax.text(i + g / 2, e * 100 + 1, f"{e*100:.1f}", ha="center", fontsize=8)
    kaydet(fig, "fig_politika_uyum.png")


def fig_politika_artik(ozet):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(ozet))
    ax.bar(x, ozet["artik_tahmin_orani"] * 100, color=RENK["gri"])
    ax.set_xticks(x)
    ax.set_xticklabels(ozet["politika"])
    ax.set_ylabel("Artık tahmin edilebilirlik (%)")
    ax.set_title("Politikayı Geçen Parolalarda Hâlâ Çok Yaygın Olanların Oranı")
    for i, v in enumerate(ozet["artik_tahmin_orani"]):
        ax.text(i, v * 100 + 0.05, f"{v*100:.2f}", ha="center", fontsize=8)
    kaydet(fig, "fig_politika_artik.png")


def fig_entropi_dagilim(dag, ozet):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pols = list(ozet["politika"])
    veriler = [dag.loc[dag[p], "ideal_entropi"].values for p in pols]
    bp = ax.boxplot(veriler, labels=pols, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#a6bddb")
    # Genel dagilim referansi
    ax.axhline(dag["ideal_entropi"].median(), color=RENK["guvenlik"], ls="--", lw=1,
               label=f"Genel medyan ({dag['ideal_entropi'].median():.1f} bit)")
    ax.set_ylabel("İdeal entropi (bit)")
    ax.set_title("Politikayı Geçen Parolaların İdeal Entropi Dağılımı")
    ax.legend()
    kaydet(fig, "fig_entropi_dagilim.png")


def fig_kirilma_cdf(dag):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    v = np.sort(dag["kirilma_log10_sn"].values)
    y = np.arange(1, len(v) + 1) / len(v)
    ax.plot(v, y * 100, color=RENK["uyum"], lw=2)
    # Referans esikler
    for sn, et in [(0, "1 sn"), (np.log10(3600), "1 saat"), (np.log10(86400 * 365), "1 yıl")]:
        ax.axvline(sn, color=RENK["gri"], ls=":", lw=1)
        ax.text(sn, 5, et, rotation=90, fontsize=8, va="bottom")
    ax.set_xlabel("Tahmini kırılma süresi (log₁₀ saniye, çevrimdışı hızlı senaryo)")
    ax.set_ylabel("Kümülatif parola oranı (%)")
    ax.set_title("Gerçek Parolaların Tahmini Kırılma Süresi (Birikimli Dağılım)")
    kaydet(fig, "fig_kirilma_cdf.png")


def fig_model_f1(metr):
    metr = metr.sort_values("f1_makro")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(metr))
    ax.barh(y, metr["f1_makro"], xerr=metr["f1_makro_std"], color=RENK["vurgu"], capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(metr["model"], fontsize=9)
    ax.set_xlabel("Makro F1 skoru (5-katlı ÇD ortalaması)")
    ax.set_xlim(0.5, 0.85)
    ax.set_title("Parola Gücü Sınıflandırıcılarının Karşılaştırması")
    for i, (f, s) in enumerate(zip(metr["f1_makro"], metr["f1_makro_std"])):
        ax.text(f + s + 0.005, i, f"{f:.4f}", va="center", fontsize=8)
    kaydet(fig, "fig_model_f1.png")


def fig_confusion(oof):
    cm = confusion_matrix(oof["y_true"], oof["y_pred"])
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(SINIF_AD)
    ax.set_yticks(range(3)); ax.set_yticklabels(SINIF_AD)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    ax.set_title("Karışıklık Matrisi (en iyi model, normalize)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n({cm[i,j]})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    kaydet(fig, "fig_confusion.png")


def fig_roc(oof):
    if not all(f"proba_{k}" in oof.columns for k in range(3)):
        print("  [atla] roc: proba sutunlari yok")
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    renkler = [RENK["uyum"], RENK["guvenlik"], RENK["vurgu"]]
    for k in range(3):
        yk = (oof["y_true"] == k).astype(int)
        fpr, tpr, _ = roc_curve(yk, oof[f"proba_{k}"])
        ax.plot(fpr, tpr, color=renkler[k], lw=2, label=f"{SINIF_AD[k]} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Yanlış Pozitif Oranı")
    ax.set_ylabel("Doğru Pozitif Oranı")
    ax.set_title("ROC Eğrileri (Bire-Karşı-Hepsi)")
    ax.legend(loc="lower right")
    kaydet(fig, "fig_roc.png")


def fig_kalibrasyon(egri, ozet):
    """Reliability diagram (kalibrasyon eğrisi) — gradyan artırma ve rastgele orman."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Kusursuz kalibrasyon")
    renk = {"Gradyan Artirma (oznitelik)": RENK["vurgu"], "Rastgele Orman (oznitelik)": RENK["guvenlik"]}
    etiket = {"Gradyan Artirma (oznitelik)": "Gradyan artırma", "Rastgele Orman (oznitelik)": "Rastgele orman"}
    brier = dict(zip(ozet["model"], ozet["brier_skor"]))
    for model, alt in egri.groupby("model"):
        alt = alt.sort_values("guven_ort")
        ax.plot(alt["guven_ort"], alt["dogruluk_gozlenen"], "o-", color=renk.get(model, RENK["gri"]),
                lw=2, label=f"{etiket.get(model, model)} (Brier={brier.get(model, float('nan')):.3f})")
    ax.set_xlabel("Ortalama tahmin güveni (bölme)")
    ax.set_ylabel("Gözlenen doğruluk (bölme)")
    ax.set_title("Olasılık Kalibrasyonu (Bire-Karşı-Hepsi)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    kaydet(fig, "fig_kalibrasyon.png")


def fig_oznitelik_onem(onem):
    onem = onem.head(12).sort_values("onem")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(onem["oznitelik"], onem["onem"], color=RENK["uyum"])
    ax.set_xlabel("Gini önem")
    ax.set_title("Rastgele Orman — En Etkili 12 Öznitelik")
    for i, v in enumerate(onem["onem"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    kaydet(fig, "fig_oznitelik_onem.png")


def main():
    ozet = pd.read_csv(SONUC / "politika_ozet.csv")
    dag = pd.read_csv(SONUC / "politika_dagilim.csv")
    metr = pd.read_csv(SONUC / "model_metrics.csv")
    oof = pd.read_csv(SONUC / "oof_tahmin.csv")
    onem = pd.read_csv(SONUC / "oznitelik_onem.csv")

    print("Figurler uretiliyor ...")
    fig_politika_uyum(ozet)
    fig_politika_artik(ozet)
    fig_entropi_dagilim(dag, ozet)
    fig_kirilma_cdf(dag)
    fig_model_f1(metr)
    fig_confusion(oof)
    fig_roc(oof)
    fig_oznitelik_onem(onem)
    kal_egri = SONUC / "kalibrasyon_egri.csv"
    if kal_egri.exists():
        fig_kalibrasyon(pd.read_csv(kal_egri), pd.read_csv(SONUC / "kalibrasyon.csv"))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
