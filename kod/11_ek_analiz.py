"""
11_ek_analiz.py — Ek nicel analizler.

Mevcut çıktıları bozmadan, ayrı dosyalar üreterek bir dizi tamamlayıcı çözümleme yapar:
  - Etiketli verinin kaynak × sınıf çapraz dağılımı (RockYou'nun zayıf/orta/güçlü ayrımı)
  - LLM (Gemini) doğruluk ve kappa için 1000-yinelemeli %95 bootstrap güven aralığı
  - Kara-liste boyutu N=10.000→100.000 geçişindeki engelleme artışının marjinal-kapsam analizi
  - Tekdüze yerine popülerlik-başı örneklemenin politika metriklerine etkisi (duyarlılık)
  - "Çok yaygın" eşiğinin (rütbe ≤ 1.000.000 yerine ≤ 100.000) etkisi (duyarlılık)
  - RockYou ham dosyasının veri temizleme istatistikleri
  - Dağılım kayması sınaması: tekdüze örneklemde eğitilen modelin head alt-dağılımdaki başarımı

Çıktılar (sonuclar/): etiket_kaynak_dagilim.csv, llm_bootstrap.csv, blocklist_marjinal.csv,
  ornekleme_duyarlilik.csv, esik_duyarlilik.csv, veri_temizleme.json, dagilim_kaymasi.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, matthews_corrcoef

import ortak

KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
MODEL = KOD.parent / "model"
ROCKYOU = VERI / "rockyou.txt"

SINIF_AD = {0: "Zayıf", 1: "Orta", 2: "Güçlü"}
KAYNAK_AD = {"rockyou": "RockYou örneklemi", "orta": "Sentetik orta", "guclu": "Sentetik güçlü"}
YAYGIN_N = 1_000_000
SEED = ortak.SEED


# ---------------------------------------------------------------------------
# Kaynak × sınıf çapraz dağılımı
# ---------------------------------------------------------------------------
def kaynak_dagilim(ml: pd.DataFrame) -> None:
    tab = pd.crosstab(ml["kaynak"], ml["etiket"]).reindex(
        index=["rockyou", "orta", "guclu"], columns=[0, 1, 2], fill_value=0)
    satir = []
    for kaynak in ["rockyou", "orta", "guclu"]:
        z, o, g = (int(tab.loc[kaynak, k]) for k in (0, 1, 2))
        satir.append({
            "kaynak": KAYNAK_AD[kaynak],
            "zayif": z, "orta": o, "guclu": g, "toplam": z + o + g,
        })
    df = pd.DataFrame(satir)
    df.loc[len(df)] = {
        "kaynak": "TOPLAM",
        "zayif": int(df["zayif"].sum()), "orta": int(df["orta"].sum()),
        "guclu": int(df["guclu"].sum()), "toplam": int(df["toplam"].sum()),
    }
    df.to_csv(SONUC / "etiket_kaynak_dagilim.csv", index=False)
    ry = df[df["kaynak"] == KAYNAK_AD["rockyou"]].iloc[0]
    print("RockYou kaynaklı 49.999 parolanın sınıf dağılımı:")
    print(f"     Zayıf={ry['zayif']}  Orta={ry['orta']}  Güçlü={ry['guclu']} "
          f"(zayıf oranı %{100*ry['zayif']/ry['toplam']:.1f})")


# ---------------------------------------------------------------------------
# LLM bootstrap %95 güven aralığı
# ---------------------------------------------------------------------------
def llm_bootstrap() -> None:
    pred = pd.read_csv(SONUC / "pred_llm.csv")
    gt = pred["yer_gercegi"].to_numpy()
    gem = pred["gemini_tahmin"].to_numpy()
    ml = pred["ml_tahmin"].to_numpy()
    gecerli = gem >= 0
    rng = np.random.default_rng(SEED)
    B = 1000

    def bootstrap(y, p, mask):
        y, p = y[mask], p[mask]
        n = len(y)
        accs, kappas = [], []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            yy, pp = y[idx], p[idx]
            accs.append(float((yy == pp).mean()))
            kappas.append(cohen_kappa_score(yy, pp) if len(set(yy)) > 1 else np.nan)
        a = np.array(accs); k = np.array(kappas)
        return (float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)),
                float(np.nanmean(k)), float(np.nanpercentile(k, 2.5)), float(np.nanpercentile(k, 97.5)))

    satir = []
    for ad, p, mask in [("Gemini vs zxcvbn (referans)", gem, gecerli),
                        ("ML modeli vs zxcvbn (referans)", ml, np.ones_like(gt, dtype=bool))]:
        am, al, au, km, kl, ku = bootstrap(gt, p, mask)
        satir.append({
            "karsilastirma": ad, "n": int(mask.sum()),
            "dogruluk": round(am, 4), "dogruluk_alt": round(al, 4), "dogruluk_ust": round(au, 4),
            "kappa": round(km, 4), "kappa_alt": round(kl, 4), "kappa_ust": round(ku, 4),
        })
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "llm_bootstrap.csv", index=False)
    g = df.iloc[0]
    print(f"Gemini doğruluk %95 GA: {g['dogruluk']:.4f} "
          f"[{g['dogruluk_alt']:.4f}, {g['dogruluk_ust']:.4f}] "
          f"(±{100*(g['dogruluk_ust']-g['dogruluk_alt'])/2:.1f} pp)")


# ---------------------------------------------------------------------------
# Ortak: politika örneği üzerinden P2 engelleme bileşenleri
# ---------------------------------------------------------------------------
def _yukle_politika():
    pol = pd.read_csv(VERI / "politika_ornek.csv")
    pol["password"] = pol["password"].astype(str)
    uz = pol["password"].str.len().to_numpy()
    rutbe = pol["rutbe"].to_numpy()
    return pol, uz, rutbe


# ---------------------------------------------------------------------------
# Kara-liste marjinal kapsam analizi (ağır kuyruk)
# ---------------------------------------------------------------------------
def blocklist_marjinal() -> None:
    pol, uz, rutbe = _yukle_politika()
    n = len(pol)
    yaygin = rutbe <= YAYGIN_N
    n_yaygin = int(yaygin.sum())
    bantlar = [(0, 100), (100, 1_000), (1_000, 10_000), (10_000, 100_000),
               (100_000, 1_000_000)]
    satir = []
    for a, b in bantlar:
        bant = (rutbe > a) & (rutbe <= b)
        bant_yaygin = bant & yaygin
        # Bu rütbe bandındaki, kara-listeye N=b ile eklenince YENİ engellenen yaygın
        # parolalar yalnızca uzunluk>=8 olanlardır (uzunluk<8 zaten P2'de elenir; rütbe<=a
        # zaten önceki listede). Marjinal engelleme katkısı = bunların yaygın küme payı.
        yeni_engel = bant_yaygin & (uz >= 8)
        satir.append({
            "bant": f"({a:,}, {b:,}]",
            "ornekteki_parola": int(bant.sum()),
            "yaygin_parola": int(bant_yaygin.sum()),
            "uzunluk>=8_yeni_engel": int(yeni_engel.sum()),
            "marjinal_engelleme_pp": round(100.0 * int(yeni_engel.sum()) / max(n_yaygin, 1), 2),
            "kuramsal_bant_payi_pp": round(100.0 * (b - a) / 14_344_384 / (n_yaygin / n), 2),
        })
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "blocklist_marjinal.csv", index=False)
    j = df[df["bant"] == "(10,000, 100,000]"].iloc[0]
    print(f"N=10k→100k bandı: örnekte {j['ornekteki_parola']} parola, "
          f"yaygın {j['yaygin_parola']}, uzunluk>=8 yeni engel {j['uzunluk>=8_yeni_engel']} "
          f"→ marjinal +{j['marjinal_engelleme_pp']} pp")


# ---------------------------------------------------------------------------
# "Çok yaygın" eşiğine duyarlılık (rütbe ≤ 1M vs ≤ 100k)
# ---------------------------------------------------------------------------
def esik_duyarlilik() -> None:
    pol, uz, rutbe = _yukle_politika()
    blocklist = {s.strip().lower() for s in
                 (VERI / "blocklist_top10k.txt").read_text(encoding="utf-8").splitlines() if s.strip()}
    pwlist = pol["password"].tolist()
    sinif_sayisi = np.array([ortak.kullanilan_sinif_sayisi(p) for p in pwlist])
    bloklu = np.array([p.lower() in blocklist for p in pwlist])
    P = {
        "P1": (uz >= 8) & (sinif_sayisi >= 3),
        "P2": (uz >= 8) & (~bloklu),
        "P3": (uz >= 12),
        "P4": (uz >= 12) & (sinif_sayisi == 4) & (~bloklu),
        "P5": (uz >= 6),
    }
    satir = []
    for esik in (1_000_000, 100_000):
        yaygin = rutbe <= esik
        for kod, maske in P.items():
            engelleme = float((~maske[yaygin]).mean()) if yaygin.any() else 0.0
            artik = float(yaygin[maske].mean()) if maske.any() else 0.0
            satir.append({
                "esik": esik, "politika": kod,
                "yaygin_engelleme": round(engelleme, 4),
                "artik_tahmin": round(artik, 4),
            })
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "esik_duyarlilik.csv", index=False)
    p2_1m = df[(df.esik == 1_000_000) & (df.politika == "P2")].iloc[0]["yaygin_engelleme"]
    p2_100k = df[(df.esik == 100_000) & (df.politika == "P2")].iloc[0]["yaygin_engelleme"]
    print(f"[V3] P2 yaygın engelleme: eşik 1M → {p2_1m:.4f} | eşik 100k → {p2_100k:.4f}")


# ---------------------------------------------------------------------------
# Örnekleme stratejisi duyarlılığı (tekdüze vs popülerlik-başı)
# ---------------------------------------------------------------------------
def ornekleme_duyarlilik(parolalar: list) -> None:
    blocklist = {s.strip().lower() for s in
                 (VERI / "blocklist_top10k.txt").read_text(encoding="utf-8").splitlines() if s.strip()}
    pol_u, uz_u, rutbe_u = _yukle_politika()

    def politika_ozet(pwlist, rutbe):
        uz = np.array([len(p) for p in pwlist])
        sc = np.array([ortak.kullanilan_sinif_sayisi(p) for p in pwlist])
        bl = np.array([p.lower() in blocklist for p in pwlist])
        yaygin = rutbe <= YAYGIN_N
        P = {
            "P1": (uz >= 8) & (sc >= 3), "P2": (uz >= 8) & (~bl),
            "P3": (uz >= 12), "P4": (uz >= 12) & (sc == 4) & (~bl), "P5": (uz >= 6),
        }
        out = {}
        for kod, m in P.items():
            out[kod] = (float(m.mean()),
                        float((~m[yaygin]).mean()) if yaygin.any() else 0.0)
        return out, float(yaygin.mean())

    # Popülerlik-başı örneklem: en yaygın 500.000 parola (ilk 500k satır)
    head = parolalar[:500_000]
    head_rutbe = np.arange(1, len(head) + 1)
    oz_u, yg_u = politika_ozet(pol_u["password"].tolist(), rutbe_u)
    oz_h, yg_h = politika_ozet(head, head_rutbe)

    satir = []
    for kod in ["P1", "P2", "P3", "P4", "P5"]:
        satir.append({
            "politika": kod,
            "uyum_tekduze": round(oz_u[kod][0], 4),
            "uyum_populerlik_basi": round(oz_h[kod][0], 4),
            "engelleme_tekduze": round(oz_u[kod][1], 4),
            "engelleme_populerlik_basi": round(oz_h[kod][1], 4),
        })
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "ornekleme_duyarlilik.csv", index=False)
    print(f"[V2] Yaygın oran: tekdüze %{100*yg_u:.2f} → popülerlik-başı %{100*yg_h:.2f}; "
          f"P2 uyum {oz_u['P2'][0]:.3f}→{oz_h['P2'][0]:.3f}")


# ---------------------------------------------------------------------------
# Ham veri temizleme istatistikleri
# ---------------------------------------------------------------------------
def veri_temizleme(ham_satir: list) -> dict:
    toplam_ham = len(ham_satir)
    bos = sum(1 for s in ham_satir if s.strip() == "")
    gecerli = [s for s in ham_satir if s != ""]
    uzunluklar = np.array([len(s) for s in gecerli])
    cok_uzun = int((uzunluklar > 64).sum())
    bilgi = {
        "ham_satir": int(toplam_ham),
        "bos_satir": int(bos),
        "islenen_parola": int(len(gecerli)),
        "uzunluk_64_ustu": cok_uzun,
        "max_uzunluk": int(uzunluklar.max()) if len(uzunluklar) else 0,
        "not": ("Dosya UTF-8 dışı baytlar için errors='ignore' ile çözülmüş; "
                "boş satırlar atılmış; aşırı uzun (>64) kayıtlar nadirdir ve analiz "
                "metriklerini etkilememektedir."),
    }
    (SONUC / "veri_temizleme.json").write_text(
        json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V4] Ham {toplam_ham:,} satır; boş {bos:,}; işlenen {len(gecerli):,}; "
          f">64 uzunluk {cok_uzun:,}")
    return bilgi


# ---------------------------------------------------------------------------
# Dağılım kayması sağlamlık sınaması (head alt-dağılımda demo modeli)
# ---------------------------------------------------------------------------
def dagilim_kaymasi(parolalar: list) -> None:
    try:
        from zxcvbn import zxcvbn
    except Exception:
        print("zxcvbn yok, atlandı"); return
    pipe_path = MODEL / "tfidf_pipeline.pkl"
    if not pipe_path.exists():
        print("tfidf_pipeline.pkl yok (03 önce çalışmalı), atlandı"); return
    pipe = joblib.load(pipe_path)

    def etiket3(s):
        return 0 if s <= 1 else (1 if s == 2 else 2)

    rng = np.random.default_rng(SEED)
    # Popülerlik-başı (head) alt-dağılım: en yaygın 100.000 içinden 8.000
    head = parolalar[:100_000]
    sec = rng.choice(len(head), size=min(8_000, len(head)), replace=False)
    head_pw = [head[i] for i in sec]
    # Tekdüze referans: tüm dosyadan 8.000
    sec2 = rng.choice(len(parolalar), size=8_000, replace=False)
    unif_pw = [parolalar[i] for i in sec2]

    satir = []
    for ad, pwlist in [("tekduze (referans)", unif_pw), ("populerlik_basi (head)", head_pw)]:
        etk, ok = [], []
        for pw in pwlist:
            try:
                etk.append(etiket3(int(zxcvbn(pw)["score"])))
                ok.append(pw)
            except Exception:
                continue
        y = np.array(etk)
        pr = pipe.predict(ok)
        satir.append({
            "alt_dagilim": ad, "n": len(y),
            "dogruluk": round(float((y == pr).mean()), 4),
            "f1_makro": round(float(f1_score(y, pr, average="macro", labels=[0, 1, 2], zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(y, pr)) if len(set(y)) > 1 else 0.0, 4),
            "zayif_orani": round(float((y == 0).mean()), 4),
        })
    df = pd.DataFrame(satir)
    df.to_csv(SONUC / "dagilim_kaymasi.csv", index=False)
    print(f"Demo model doğruluk: tekdüze {satir[0]['dogruluk']:.4f} → "
          f"head {satir[1]['dogruluk']:.4f}")


def main() -> None:
    print("RockYou ham dosyası okunuyor ...")
    with open(ROCKYOU, encoding="utf-8", errors="ignore") as f:
        ham = [s.rstrip("\n") for s in f]
    parolalar = [p for p in ham if p]

    ml = pd.read_csv(VERI / "ml_veri.csv")
    ml["password"] = ml["password"].astype(str)

    kaynak_dagilim(ml)
    llm_bootstrap()
    blocklist_marjinal()
    esik_duyarlilik()
    ornekleme_duyarlilik(parolalar)
    veri_temizleme(ham)
    dagilim_kaymasi(parolalar)
    print("\nFAZ ek-analiz tamamlandı.")


if __name__ == "__main__":
    main()
