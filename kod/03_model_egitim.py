"""
03_model_egitim.py — Parola gücü sınıflandırıcılarının eğitimi ve karşılaştırması.

İki öznitelik ailesi karşılaştırılır:
  (A) Karakter n-gram TF-IDF (ham parola dizgisi üzerinden)
  (B) Mühendislik öznitelikleri (uzunluk, karakter sınıfları, entropi, örüntüler ...)

Modeller 5-katlı tabakalı çapraz doğrulama ile değerlendirilir; doğruluk, makro
kesinlik/duyarlılık/F1 ve makro ROC-AUC (OvR) ortalama ± std olarak raporlanır.
En iyi F1'e sahip model belirlenir; demo için ham-paroladan çalışan TF-IDF boru hattı
ve öznitelik önemi için Rastgele Orman tam veride yeniden eğitilip kaydedilir.

Çıktılar:
  sonuclar/model_metrics.csv, sonuclar/oznitelik_onem.csv, sonuclar/oof_tahmin.csv,
  model/tfidf_pipeline.pkl, model/oznitelik_rf.pkl, model/best_model.txt
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
MODEL = KOD.parent / "model"
MODEL.mkdir(exist_ok=True)

N_CV = 50_000     # karsilastirma icin tabakali alt-orneklem (hiz/adillik dengesi)
SINIF_AD = ["zayif", "orta", "guclu"]
N_BIN = 10        # kalibrasyon (reliability diagram) icin guven araligi sayisi


def sinif_fpr(y_true, y_pred, n_sinif=3):
    """Sinif bazli yanlis pozitif oran (one-vs-rest):
    FPR_k = (gercekte k OLMAYIP k tahmin edilen) / (gercekte k olmayan)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_sinif)))
    toplam = cm.sum()
    out = []
    for k in range(n_sinif):
        fp = cm[:, k].sum() - cm[k, k]          # k tahmin edilen ama gercekte k degil
        negatif = toplam - cm[k, :].sum()        # gercekte k olmayan ornek sayisi
        out.append(fp / negatif if negatif > 0 else 0.0)
    return out


def kalibrasyon_egrisi(y_true, proba, n_bin=N_BIN):
    """Cok sinifli reliability: tum sinif olasiliklari tek-vs-hepsi olarak yiginlanir.
    Dondurur: (bin_orta, ortalama_guven, gozlenen_dogruluk, sayim)."""
    y_true = np.asarray(y_true)
    n_sinif = proba.shape[1]
    # her sinif olasiligini tek-vs-hepsi olarak yigin: p[i] -> gercek etiket y[i]
    p = np.concatenate([proba[:, k] for k in range(n_sinif)])
    y = np.concatenate([(y_true == k).astype(int) for k in range(n_sinif)])
    kenar = np.linspace(0.0, 1.0, n_bin + 1)
    idx = np.clip(np.digitize(p, kenar[1:-1]), 0, n_bin - 1)
    satir = []
    for b in range(n_bin):
        m_b = idx == b
        if m_b.sum() == 0:
            continue
        satir.append({
            "bin": b,
            "guven_ort": round(float(p[m_b].mean()), 4),
            "dogruluk_gozlenen": round(float(y[m_b].mean()), 4),
            "sayim": int(m_b.sum()),
        })
    return satir


def model_listesi():
    """(ad, aile, estimator, proba_var) listesi döndürür."""
    return [
        ("Lojistik Regresyon (TF-IDF)", "tfidf",
         Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3)),
                   ("clf", LogisticRegression(max_iter=400, C=5.0))]), True),
        ("Multinomial Naive Bayes (TF-IDF)", "tfidf",
         Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3)),
                   ("clf", MultinomialNB())]), True),
        ("Lineer SVM (TF-IDF)", "tfidf",
         Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3)),
                   ("clf", LinearSVC())]), False),
        ("Lojistik Regresyon (oznitelik)", "oznitelik",
         Pipeline([("olcek", StandardScaler()), ("clf", LogisticRegression(max_iter=400))]), True),
        ("K En Yakin Komsu (oznitelik)", "oznitelik",
         Pipeline([("olcek", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=15))]), True),
        ("Rastgele Orman (oznitelik)", "oznitelik",
         RandomForestClassifier(n_estimators=200, random_state=ortak.SEED, n_jobs=-1), True),
        ("Gradyan Artirma (oznitelik)", "oznitelik",
         HistGradientBoostingClassifier(random_state=ortak.SEED), True),
    ]


def main() -> None:
    df = pd.read_csv(VERI / "ml_veri.csv")
    df["password"] = df["password"].astype(str)

    # Tabakali alt-orneklem (karsilastirma icin)
    if len(df) > N_CV:
        df_cv = df.groupby("etiket", group_keys=False).sample(
            frac=N_CV / len(df), random_state=ortak.SEED
        ).reset_index(drop=True)
    else:
        df_cv = df
    print(f"Tum veri: {len(df):,} | CV ornegi: {len(df_cv):,}")

    y = df_cv["etiket"].to_numpy()
    X_oz = df_cv[ortak.OZNITELIK_ADLARI].to_numpy()
    X_tf = df_cv["password"].tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=ortak.SEED)
    skor = {"acc": "accuracy", "prec": "precision_macro",
            "rec": "recall_macro", "f1": "f1_macro"}

    kaynak_cv = df_cv["kaynak"].to_numpy()  # OOF satirlarinin kaynak (rockyou/orta/guclu) izi

    sonuc_satir = []
    oof_sakla = {}  # model -> (labels, proba|None)  (en iyi modelin ayrintili analizi icin)
    for ad, aile, est, proba_var in model_listesi():
        X = X_tf if aile == "tfidf" else X_oz
        cv = cross_validate(est, X, y, cv=skf, scoring=skor, n_jobs=-1, return_train_score=False)
        satir = {
            "model": ad, "aile": aile,
            "dogruluk": round(cv["test_acc"].mean(), 4), "dogruluk_std": round(cv["test_acc"].std(), 4),
            "kesinlik": round(cv["test_prec"].mean(), 4), "kesinlik_std": round(cv["test_prec"].std(), 4),
            "duyarlilik": round(cv["test_rec"].mean(), 4), "duyarlilik_std": round(cv["test_rec"].std(), 4),
            "f1_makro": round(cv["test_f1"].mean(), 4), "f1_makro_std": round(cv["test_f1"].std(), 4),
            "egitim_sure_sn": round(cv["fit_time"].mean(), 3),
        }
        # Yiginlanmis katman-disi (OOF) etiket/olasilik — MCC, sinif-FPR ve ROC-AUC icin
        proba = None
        if proba_var:
            try:
                proba = cross_val_predict(est, X, y, cv=skf, method="predict_proba", n_jobs=-1)
                labels = proba.argmax(axis=1)
                satir["roc_auc_ovr"] = round(roc_auc_score(y, proba, multi_class="ovr", average="macro"), 4)
            except Exception as e:
                proba = None
                labels = cross_val_predict(est, X, y, cv=skf, n_jobs=-1)
                satir["roc_auc_ovr"] = np.nan
                print(f"  [uyari] {ad} roc_auc hesaplanamadi: {e}")
        else:
            labels = cross_val_predict(est, X, y, cv=skf, n_jobs=-1)
            satir["roc_auc_ovr"] = np.nan
        # MCC ve sinif bazli FPR
        satir["mcc"] = round(matthews_corrcoef(y, labels), 4)
        fpr = sinif_fpr(y, labels)
        satir["fpr_zayif"] = round(fpr[0], 4)
        satir["fpr_orta"] = round(fpr[1], 4)
        satir["fpr_guclu"] = round(fpr[2], 4)
        oof_sakla[ad] = (labels, proba)
        sonuc_satir.append(satir)
        print(f"  {ad:38s} F1={satir['f1_makro']:.4f}  Acc={satir['dogruluk']:.4f}  MCC={satir['mcc']:.4f}")

    metr = pd.DataFrame(sonuc_satir).sort_values("f1_makro", ascending=False).reset_index(drop=True)
    metr.to_csv(SONUC / "model_metrics.csv", index=False)

    en_iyi = metr.iloc[0]["model"]
    print(f"\nEn iyi model (F1): {en_iyi}")

    # --- OOF tahminleri (figurler + ayrintili analiz icin) — en iyi modelden ---
    oof, oof_proba = oof_sakla[en_iyi]
    oof_df = pd.DataFrame({"y_true": y, "y_pred": oof, "kaynak": kaynak_cv})
    if oof_proba is not None:
        for k in range(oof_proba.shape[1]):
            oof_df[f"proba_{k}"] = oof_proba[:, k]
    oof_df.to_csv(SONUC / "oof_tahmin.csv", index=False)

    # --- Sinif bazli metrik tablosu (en iyi model) — kesinlik/duyarlilik/F1/FPR/destek ---
    prec, rec, f1c, dest = precision_recall_fscore_support(y, oof, labels=[0, 1, 2], zero_division=0)
    fpr_best = sinif_fpr(y, oof)
    sinif_df = pd.DataFrame({
        "sinif": SINIF_AD,
        "kesinlik": np.round(prec, 4),
        "duyarlilik": np.round(rec, 4),
        "f1": np.round(f1c, 4),
        "fpr": np.round(fpr_best, 4),
        "destek": dest.astype(int),
    })
    sinif_df.to_csv(SONUC / "sinif_metrik.csv", index=False)

    # --- RockYou-only alt kume basarimi: sentetik veri haric ---
    ry = kaynak_cv == "rockyou"
    ry_satir = []
    for ad_kume, maske in [("tum_veri", np.ones_like(ry, dtype=bool)), ("yalniz_rockyou", ry)]:
        yt, yp = y[maske], oof[maske]
        p_, r_, f_, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2],
                                                         average="macro", zero_division=0)
        ry_satir.append({
            "alt_kume": ad_kume,
            "n": int(maske.sum()),
            "dogruluk": round(float((yt == yp).mean()), 4),
            "f1_makro": round(float(f_), 4),
            "mcc": round(matthews_corrcoef(yt, yp), 4),
            "zayif_duyarlilik": round(float(((yp == 0) & (yt == 0)).sum() / max((yt == 0).sum(), 1)), 4),
        })
    pd.DataFrame(ry_satir).to_csv(SONUC / "rockyou_only_metrik.csv", index=False)

    # --- Kalibrasyon + Brier: gradyan artirma ve rastgele orman ---
    kal_ozet, kal_egri = [], []
    for ad in ["Gradyan Artirma (oznitelik)", "Rastgele Orman (oznitelik)"]:
        _, pr = oof_sakla.get(ad, (None, None))
        if pr is None:
            continue
        # Cok sinifli Brier: tek-vs-hepsi ortalamasi
        Y = np.zeros_like(pr)
        for k in range(pr.shape[1]):
            Y[:, k] = (y == k).astype(float)
        brier = float(np.mean(np.sum((pr - Y) ** 2, axis=1)))
        kal_ozet.append({"model": ad, "brier_skor": round(brier, 4)})
        for satir in kalibrasyon_egrisi(y, pr):
            satir["model"] = ad
            kal_egri.append(satir)
    pd.DataFrame(kal_ozet).to_csv(SONUC / "kalibrasyon.csv", index=False)
    pd.DataFrame(kal_egri).to_csv(SONUC / "kalibrasyon_egri.csv", index=False)

    # --- Demo boru hatti (ham parola -> etiket): tam veride yeniden egit ---
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3)),
        ("clf", LogisticRegression(max_iter=400, C=5.0)),
    ])
    tfidf_pipe.fit(df["password"].tolist(), df["etiket"].to_numpy())
    joblib.dump(tfidf_pipe, MODEL / "tfidf_pipeline.pkl")

    # --- Oznitelik onemi: Rastgele Orman tam veride ---
    rf = RandomForestClassifier(n_estimators=300, random_state=ortak.SEED, n_jobs=-1)
    rf.fit(df[ortak.OZNITELIK_ADLARI].to_numpy(), df["etiket"].to_numpy())
    joblib.dump(rf, MODEL / "oznitelik_rf.pkl")
    onem = pd.DataFrame({
        "oznitelik": ortak.OZNITELIK_ADLARI,
        "onem": rf.feature_importances_,
    }).sort_values("onem", ascending=False).reset_index(drop=True)
    onem["onem"] = onem["onem"].round(4)
    onem.to_csv(SONUC / "oznitelik_onem.csv", index=False)

    (MODEL / "best_model.txt").write_text(en_iyi, encoding="utf-8")

    print("\n=== MODEL METRIKLERI ===")
    print(metr.to_string(index=False))
    print("\n=== OZNITELIK ONEMI (ilk 10) ===")
    print(onem.head(10).to_string(index=False))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
