"""
ortak.py — Parola Politikası Analiz Aracı için ortak yardımcı fonksiyonlar.

Bu modül; öznitelik çıkarımı, entropi hesabı, parola politikaları ve tahmini
kırılma süresi mantığının TEK kaynağıdır. Hem eğitim/analiz boru hattı (kod/0X_*.py)
hem de Streamlit aracı (web/app.py) bu modülü içe aktarır. Böylece kod tekrarı önlenir
ve betikler ile araç aynı tanımları kullanır.

Tüm fonksiyonlar deterministiktir. Rastgelelik içeren üretim fonksiyonlarında tohum
(seed) dışarıdan verilir.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
SEED = 42

# Karakter sınıfları
KUCUK = set(string.ascii_lowercase)
BUYUK = set(string.ascii_uppercase)
RAKAM = set(string.digits)
OZEL = set(string.punctuation + " ")

# Klavye satırları (qwerty) — yürüyüş (walk) tespiti için
_KLAVYE_SATIRLAR = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890"]

# Yaygın saldırı hız senaryoları (tahmin / saniye)
HIZ_SENARYO = {
    "cevrimici_kisitli": 1e2,        # çevrimiçi, oran sınırlı
    "cevrimici": 1e3,                # çevrimiçi, sınırsız
    "cevrimdisi_bcrypt": 1e4,        # çevrimdışı, yavaş özet (bcrypt)
    "cevrimdisi_hizli": 1e10,        # çevrimdışı, hızlı özet (MD5/SHA1, GPU)
    "cevrimdisi_cok_hizli": 1e11,    # çevrimdışı, büyük GPU kümesi
}
VARSAYILAN_HIZ = HIZ_SENARYO["cevrimdisi_hizli"]


# ---------------------------------------------------------------------------
# Karakter sınıfı ölçütleri
# ---------------------------------------------------------------------------
def karakter_sayilari(pw: str) -> dict:
    """Parolada her karakter sınıfından kaç adet bulunduğunu döndürür."""
    n_kucuk = sum(1 for c in pw if c in KUCUK)
    n_buyuk = sum(1 for c in pw if c in BUYUK)
    n_rakam = sum(1 for c in pw if c in RAKAM)
    n_ozel = sum(1 for c in pw if (c not in KUCUK and c not in BUYUK and c not in RAKAM))
    return {"kucuk": n_kucuk, "buyuk": n_buyuk, "rakam": n_rakam, "ozel": n_ozel}


def kullanilan_sinif_sayisi(pw: str) -> int:
    """Parolada kullanılan farklı karakter sınıfı sayısı (0-4)."""
    s = karakter_sayilari(pw)
    return sum(1 for v in s.values() if v > 0)


def karakter_uzayi_boyutu(pw: str) -> int:
    """Parolanın kullandığı karakter sınıflarına göre kuramsal alfabe boyutu."""
    boyut = 0
    if any(c in KUCUK for c in pw):
        boyut += 26
    if any(c in BUYUK for c in pw):
        boyut += 26
    if any(c in RAKAM for c in pw):
        boyut += 10
    if any(c not in KUCUK and c not in BUYUK and c not in RAKAM for c in pw):
        boyut += 33  # yaklaşık özel karakter + boşluk
    return max(boyut, 1)


# ---------------------------------------------------------------------------
# Entropi
# ---------------------------------------------------------------------------
def shannon_entropi(pw: str) -> float:
    """Parolanın karakter dağılımına dayalı Shannon entropisi (bit cinsinden, toplam).

    H = uzunluk * (-Σ p_i log2 p_i). Tekrarlı karakterleri cezalandırır.
    """
    if not pw:
        return 0.0
    n = len(pw)
    sayac = Counter(pw)
    karakter_basina = -sum((c / n) * math.log2(c / n) for c in sayac.values())
    return karakter_basina * n


def ideal_entropi(pw: str) -> float:
    """Karakter uzayına dayalı ideal (üst sınır) entropi: uzunluk * log2(alfabe)."""
    if not pw:
        return 0.0
    return len(pw) * math.log2(karakter_uzayi_boyutu(pw))


# ---------------------------------------------------------------------------
# Örüntü tespiti
# ---------------------------------------------------------------------------
def ardisik_var(pw: str, esik: int = 3) -> bool:
    """abc / 123 gibi en az `esik` uzunlukta artan ardışık dizi var mı."""
    if len(pw) < esik:
        return False
    ardisik = 1
    for i in range(1, len(pw)):
        if ord(pw[i]) - ord(pw[i - 1]) == 1:
            ardisik += 1
            if ardisik >= esik:
                return True
        else:
            ardisik = 1
    return False


def tekrar_var(pw: str, esik: int = 3) -> bool:
    """aaa / 111 gibi aynı karakterin `esik` kez üst üste tekrarı var mı."""
    if len(pw) < esik:
        return False
    return re.search(r"(.)\1{" + str(esik - 1) + ",}", pw) is not None


def klavye_yuruyusu_var(pw: str, esik: int = 4) -> bool:
    """qwerty / asdf gibi klavye satırı parçası içeriyor mu."""
    dusuk = pw.lower()
    for satir in _KLAVYE_SATIRLAR:
        for i in range(len(satir) - esik + 1):
            parca = satir[i:i + esik]
            if parca in dusuk or parca[::-1] in dusuk:
                return True
    return False


def yil_var(pw: str) -> bool:
    """1900-2099 arası dört haneli bir yıl içeriyor mu."""
    return re.search(r"(19|20)\d{2}", pw) is not None


# ---------------------------------------------------------------------------
# Öznitelik çıkarımı (ML ve araç için ortak)
# ---------------------------------------------------------------------------
# Modelin kullandığı sayısal öznitelik adları (sıra sabittir).
OZNITELIK_ADLARI = [
    "uzunluk",
    "n_kucuk", "n_buyuk", "n_rakam", "n_ozel",
    "oran_kucuk", "oran_buyuk", "oran_rakam", "oran_ozel",
    "sinif_sayisi",
    "benzersiz_oran",
    "shannon_entropi", "ideal_entropi",
    "ardisik", "tekrar", "klavye", "yil",
    "sadece_rakam", "sadece_harf",
]


def oznitelikler(pw: str) -> dict:
    """Tek bir parola için sayısal öznitelik sözlüğü döndürür.

    Anahtar sırası OZNITELIK_ADLARI ile aynıdır; ML boru hattı ve Streamlit aracı
    aynı vektörü üretir.
    """
    pw = "" if pw is None else str(pw)
    n = len(pw)
    s = karakter_sayilari(pw)
    paydadan = max(n, 1)
    benzersiz = len(set(pw)) / paydadan if n else 0.0
    return {
        "uzunluk": n,
        "n_kucuk": s["kucuk"],
        "n_buyuk": s["buyuk"],
        "n_rakam": s["rakam"],
        "n_ozel": s["ozel"],
        "oran_kucuk": s["kucuk"] / paydadan,
        "oran_buyuk": s["buyuk"] / paydadan,
        "oran_rakam": s["rakam"] / paydadan,
        "oran_ozel": s["ozel"] / paydadan,
        "sinif_sayisi": kullanilan_sinif_sayisi(pw),
        "benzersiz_oran": benzersiz,
        "shannon_entropi": shannon_entropi(pw),
        "ideal_entropi": ideal_entropi(pw),
        "ardisik": int(ardisik_var(pw)),
        "tekrar": int(tekrar_var(pw)),
        "klavye": int(klavye_yuruyusu_var(pw)),
        "yil": int(yil_var(pw)),
        "sadece_rakam": int(n > 0 and pw.isdigit()),
        "sadece_harf": int(n > 0 and pw.isalpha()),
    }


def oznitelik_vektoru(pw: str) -> list:
    """oznitelikler() çıktısını OZNITELIK_ADLARI sırasına göre liste olarak verir."""
    d = oznitelikler(pw)
    return [d[ad] for ad in OZNITELIK_ADLARI]


# ---------------------------------------------------------------------------
# Parola politikaları
# ---------------------------------------------------------------------------
# Politika tanımları. Her biri (kod, ad, kontrol_fn).
def _p1(pw, blocklist):  # Geleneksel kompozisyon
    return len(pw) >= 8 and kullanilan_sinif_sayisi(pw) >= 3


def _p2(pw, blocklist):  # NIST SP 800-63B
    return len(pw) >= 8 and pw.lower() not in blocklist


def _p3(pw, blocklist):  # Uzunluk temelli
    return len(pw) >= 12


def _p4(pw, blocklist):  # Sıkı kurumsal
    return len(pw) >= 12 and kullanilan_sinif_sayisi(pw) == 4 and pw.lower() not in blocklist


def _p5(pw, blocklist):  # Zayıf / eski
    return len(pw) >= 6


POLITIKALAR = [
    ("P1", "Geleneksel kompozisyon (>=8, >=3 sinif)", _p1),
    ("P2", "NIST SP 800-63B (>=8, kara-liste)", _p2),
    ("P3", "Uzunluk temelli (>=12)", _p3),
    ("P4", "Siki kurumsal (>=12, 4 sinif, kara-liste)", _p4),
    ("P5", "Zayif/eski (>=6)", _p5),
]


def politika_uyum(pw: str, blocklist: set | None = None) -> dict:
    """Bir parolanın her politikaya uyup uymadığını {kod: bool} olarak döndürür."""
    blocklist = blocklist or set()
    pw = "" if pw is None else str(pw)
    return {kod: bool(fn(pw, blocklist)) for kod, ad, fn in POLITIKALAR}


# ---------------------------------------------------------------------------
# Tahmini kırılma süresi
# ---------------------------------------------------------------------------
def kirilma_suresi_sn(tahmin_sayisi: float, hiz: float = VARSAYILAN_HIZ) -> float:
    """Ortalama kırılma süresi (saniye). Beklenen deneme = tahmin_sayisi / 2."""
    return (tahmin_sayisi / 2.0) / hiz


def entropi_to_tahmin(entropi_bits: float) -> float:
    """Entropi bitinden kaba-kuvvet için toplam tahmin sayısı (2^H)."""
    # Çok büyük üsleri sınırla (taşmayı önle)
    return 2.0 ** min(entropi_bits, 200)


def sure_okunabilir(saniye: float) -> str:
    """Saniyeyi insan-okur biçime çevirir (saniye/dakika/saat/gun/yil)."""
    if saniye < 1:
        return "aninda"
    birimler = [
        ("yil", 365 * 24 * 3600),
        ("gun", 24 * 3600),
        ("saat", 3600),
        ("dakika", 60),
        ("saniye", 1),
    ]
    for ad, sn in birimler:
        if saniye >= sn:
            deger = saniye / sn
            if deger >= 1e6:
                return f"{deger:.2e} {ad}"
            return f"{deger:.1f} {ad}"
    return "aninda"


# ---------------------------------------------------------------------------
# Sentetik güçlü/orta parola üretimi (ML etiketli veri dengelemesi için)
# ---------------------------------------------------------------------------
def uret_guclu(rng, n: int) -> list:
    """n adet rastgele güçlü parola (12-20 karakter, 4 sınıf karışık)."""
    havuz = string.ascii_lowercase + string.ascii_uppercase + string.digits + "!@#$%^&*?-_+"
    out = []
    for _ in range(n):
        uzunluk = rng.randint(12, 20)
        out.append("".join(rng.choice(havuz) for _ in range(uzunluk)))
    return out


def uret_orta(rng, n: int) -> list:
    """n adet 'orta' parola (8-11 karakter, kelime + rakam + bazen sembol)."""
    koklar = ["love", "admin", "user", "game", "phone", "music", "house", "summer",
              "winter", "dragon", "master", "tiger", "angel", "happy", "monkey"]
    out = []
    for _ in range(n):
        kok = rng.choice(koklar)
        kok = kok.capitalize() if rng.random() < 0.5 else kok
        ek = str(rng.randint(0, 9999))
        sembol = rng.choice(["", "!", ".", "_", "@"])
        pw = kok + ek + sembol
        out.append(pw[:11] if len(pw) > 11 else pw)
    return out
