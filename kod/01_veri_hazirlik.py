"""
01_veri_hazirlik.py — Veri hazırlık.

Yapılanlar:
  1. RockYou sızdırılmış parola külliyatı okunur (satır numarası = popülerlik rütbesi).
  2. Kara-liste (en yaygın 10.000) ve politika analizi için tekdüze rastgele örneklem
     (varsayılan 500.000) çıkarılır; her parolaya popülerlik rütbesi eklenir.
  3. Denetimli ML için etiketli veri seti kurulur: RockYou örneklemi + sentetik orta/güçlü
     parolalar, zxcvbn ile 0-4 skorlanır ve üç sınıfa (zayıf/orta/güçlü) eşlenir.
  4. Her parola için sayısal öznitelikler (ortak.oznitelikler) çıkarılır.

Çıktılar:
  data/politika_ornek.csv, data/blocklist_top10k.txt, data/ml_veri.csv, sonuclar/veri_ozeti.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from zxcvbn import zxcvbn

import ortak

# ---------------------------------------------------------------------------
# Yollar ve parametreler
# ---------------------------------------------------------------------------
KOD = Path(__file__).resolve().parent
VERI = KOD / "data"
SONUC = KOD.parent / "sonuclar"
VERI.mkdir(exist_ok=True)
SONUC.mkdir(exist_ok=True)

ROCKYOU = VERI / "rockyou.txt"

BLOCKLIST_N = 10_000        # kara-liste boyutu (en yaygın N parola)
YAYGIN_N = 1_000_000        # "tahmin edilebilir" eşiği (ilk N rütbe sözlük saldırısıyla kırılır)
POLITIKA_ORNEK_N = 500_000  # politika analizi için tekdüze örneklem boyutu
ML_ROCKYOU_N = 50_000       # ML için RockYou'dan örneklenecek parola
ML_ORTA_N = 25_000          # ML için üretilecek orta parola
ML_GUCLU_N = 25_000         # ML için üretilecek güçlü parola


def etiket_3sinif(skor: int) -> int:
    """zxcvbn skoru (0-4) -> üç sınıf: 0=zayif, 1=orta, 2=guclu."""
    if skor <= 1:
        return 0
    if skor == 2:
        return 1
    return 2


SINIF_AD = {0: "zayif", 1: "orta", 2: "guclu"}


def main() -> None:
    rng = random.Random(ortak.SEED)

    if not ROCKYOU.exists():
        raise FileNotFoundError(
            f"{ROCKYOU} bulunamadi. Once SecLists'ten rockyou.txt indirilmeli."
        )

    print("RockYou okunuyor ...")
    with open(ROCKYOU, encoding="utf-8", errors="ignore") as f:
        parolalar = [satir.rstrip("\n") for satir in f]
    parolalar = [p for p in parolalar if p]  # bos satirlari at
    toplam = len(parolalar)
    print(f"  toplam parola: {toplam:,}")

    # --- Kara-liste (en yaygin N) ---
    blocklist = {p.lower() for p in parolalar[:BLOCKLIST_N]}
    (VERI / "blocklist_top10k.txt").write_text(
        "\n".join(parolalar[:BLOCKLIST_N]), encoding="utf-8"
    )

    # --- Politika analizi ornegi (tekduze rastgele, rutbe korunur) ---
    print(f"Politika ornegi cikariliyor (n={POLITIKA_ORNEK_N:,}) ...")
    idx = rng.sample(range(toplam), min(POLITIKA_ORNEK_N, toplam))
    pol_df = pd.DataFrame({
        "password": [parolalar[i] for i in idx],
        "rutbe": [i + 1 for i in idx],  # 1 tabanli populerlik rutbesi
    })
    pol_df.to_csv(VERI / "politika_ornek.csv", index=False)

    # --- ML etiketli veri seti ---
    print("ML veri seti kuruluyor ...")
    ml_idx = rng.sample(range(toplam), min(ML_ROCKYOU_N, toplam))
    ry_ornek = [parolalar[i] for i in ml_idx]
    orta = ortak.uret_orta(rng, ML_ORTA_N)
    guclu = ortak.uret_guclu(rng, ML_GUCLU_N)

    kayitlar = (
        [(p, "rockyou") for p in ry_ornek]
        + [(p, "orta") for p in orta]
        + [(p, "guclu") for p in guclu]
    )
    rng.shuffle(kayitlar)

    print(f"  zxcvbn ile {len(kayitlar):,} parola etiketleniyor ...")
    satirlar = []
    for pw, kaynak in kayitlar:
        if not pw:
            continue
        try:
            skor = int(zxcvbn(pw)["score"])
        except Exception:
            continue
        oz = ortak.oznitelikler(pw)
        oz["password"] = pw
        oz["kaynak"] = kaynak
        oz["zxcvbn_skor"] = skor
        oz["etiket"] = etiket_3sinif(skor)
        satirlar.append(oz)

    ml_df = pd.DataFrame(satirlar)
    # Sutun sirasi: oznitelikler + meta
    meta = ["password", "kaynak", "zxcvbn_skor", "etiket"]
    ml_df = ml_df[ortak.OZNITELIK_ADLARI + meta]
    ml_df.to_csv(VERI / "ml_veri.csv", index=False)

    # --- Veri ozeti ---
    sinif_dagilim = ml_df["etiket"].value_counts().sort_index().to_dict()
    ozet = {
        "rockyou_toplam": toplam,
        "blocklist_n": BLOCKLIST_N,
        "yaygin_esik_n": YAYGIN_N,
        "politika_ornek_n": int(len(pol_df)),
        "ml_toplam": int(len(ml_df)),
        "ml_sinif_dagilimi": {SINIF_AD[int(k)]: int(v) for k, v in sinif_dagilim.items()},
        "ml_kaynak_dagilimi": ml_df["kaynak"].value_counts().to_dict(),
        "ml_zxcvbn_skor_dagilimi": {int(k): int(v) for k, v in
                                    ml_df["zxcvbn_skor"].value_counts().sort_index().items()},
        "politika_ornek_uzunluk_ort": float(pol_df["password"].str.len().mean()),
        "politika_ornek_uzunluk_medyan": float(pol_df["password"].str.len().median()),
        "seed": ortak.SEED,
    }
    (SONUC / "veri_ozeti.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== OZET ===")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
