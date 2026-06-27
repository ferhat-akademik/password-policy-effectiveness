"""
09_istatistik_test.py — Model karşılaştırmalarının istatistiksel anlamlılığı.

en iyi modellerin F1/doğruluk farklarının anlamlı olup olmadığı.
İki test uygulanır:
  - Dietterich 5×2cv eşleştirilmiş t-testi (doğruluk farkı, t ~ 5 sd)
  - McNemar testi (tek 70/30 bölmede iki modelin test tahminleri)

Karşılaştırmalar: Gradyan Artırma (GBM) vs Rastgele Orman (RF); GBM vs Lojistik Regresyon (öznitelik);
GBM vs Lojistik Regresyon (TF-IDF).

Çıktı: sonuclar/istatistik_test.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ortak

KOD = Path(__file__).resolve().parent
SONUC = KOD.parent / "sonuclar"
N_ORNEK = 40_000   # 5x2cv hız/denge


def yap(ad):
    if ad == "GBM":
        return ("oznitelik", HistGradientBoostingClassifier(random_state=ortak.SEED))
    if ad == "RF":
        return ("oznitelik", RandomForestClassifier(n_estimators=200, random_state=ortak.SEED, n_jobs=-1))
    if ad == "LR-oz":
        return ("oznitelik", Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=400))]))
    if ad == "LR-tfidf":
        return ("tfidf", Pipeline([("t", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3)),
                                   ("c", LogisticRegression(max_iter=400, C=5.0))]))
    raise ValueError(ad)


def besiki_2cv_t(adA, adB, Xoz, Xtf, y):
    """Dietterich 5x2cv eşleştirilmiş t-testi (doğruluk farkı A-B)."""
    aileA, mA = yap(adA); aileB, mB = yap(adB)
    XA = Xtf if aileA == "tfidf" else Xoz
    XB = Xtf if aileB == "tfidf" else Xoz
    s2 = []; ilk_d1 = None
    for i in range(5):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=ortak.SEED + i)
        d = []
        for tr, te in skf.split(Xoz, y):
            from sklearn.base import clone
            ca, cb = clone(mA), clone(mB)
            xa = [XA[j] for j in tr] if aileA == "tfidf" else XA[tr]
            xae = [XA[j] for j in te] if aileA == "tfidf" else XA[te]
            xb = [XB[j] for j in tr] if aileB == "tfidf" else XB[tr]
            xbe = [XB[j] for j in te] if aileB == "tfidf" else XB[te]
            ca.fit(xa, y[tr]); cb.fit(xb, y[tr])
            accA = (ca.predict(xae) == y[te]).mean()
            accB = (cb.predict(xbe) == y[te]).mean()
            d.append(accA - accB)
        dbar = (d[0] + d[1]) / 2
        s2.append((d[0] - dbar) ** 2 + (d[1] - dbar) ** 2)
        if ilk_d1 is None:
            ilk_d1 = d[0]
    payda = np.sqrt(np.mean(s2)) if np.mean(s2) > 0 else 1e-12
    t = ilk_d1 / payda
    p = 2 * stats.t.sf(abs(t), df=5)
    return t, p, float(np.mean(s2))


def mcnemar(adA, adB, Xoz, Xtf, y):
    aileA, mA = yap(adA); aileB, mB = yap(adB)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=ortak.SEED)
    def fit_pred(aile, m):
        X = Xtf if aile == "tfidf" else Xoz
        xt = [X[j] for j in tr] if aile == "tfidf" else X[tr]
        xe = [X[j] for j in te] if aile == "tfidf" else X[te]
        m.fit(xt, y[tr]); return m.predict(xe)
    pa = fit_pred(aileA, mA); pb = fit_pred(aileB, mB)
    yt = y[te]
    b = int(np.sum((pa == yt) & (pb != yt)))  # A doğru, B yanlış
    c = int(np.sum((pa != yt) & (pb == yt)))  # A yanlış, B doğru
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
    p = stats.chi2.sf(stat, df=1)
    return stat, p, b, c


def main():
    df = pd.read_csv(KOD / "data" / "ml_veri.csv")
    df["password"] = df["password"].astype(str)
    if len(df) > N_ORNEK:
        df = df.groupby("etiket", group_keys=False).sample(frac=N_ORNEK / len(df), random_state=ortak.SEED).reset_index(drop=True)
    y = df["etiket"].to_numpy()
    Xoz = df[ortak.OZNITELIK_ADLARI].to_numpy()
    Xtf = df["password"].tolist()
    print(f"Örnek: {len(df):,}")

    satir = []
    for a, b in [("GBM", "RF"), ("GBM", "LR-oz"), ("GBM", "LR-tfidf")]:
        t, p, ms2 = besiki_2cv_t(a, b, Xoz, Xtf, y)
        chi, pm, bb, cc = mcnemar(a, b, Xoz, Xtf, y)
        satir.append({
            "karsilastirma": f"{a} vs {b}",
            "5x2cv_t": round(t, 4), "5x2cv_p": round(p, 4),
            "mcnemar_chi2": round(chi, 4), "mcnemar_p": round(pm, 4),
            "mcnemar_b": bb, "mcnemar_c": cc,
            "anlamli_mi_0.05": "EVET" if min(p, pm) < 0.05 else "HAYIR",
        })
        print(f"  {a} vs {b}: 5x2cv t={t:.3f} p={p:.4f} | McNemar χ²={chi:.3f} p={pm:.4f}")
    out = pd.DataFrame(satir)
    out.to_csv(SONUC / "istatistik_test.csv", index=False)
    print("\n=== istatistik_test.csv ===")
    print(out.to_string(index=False))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
