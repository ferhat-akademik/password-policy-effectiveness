"""
app.py — Parola Politikası Analiz Aracı (Streamlit).

Çalıştırma:
    streamlit run web/app.py

İki sekme:
  1) Parola Analizi : Girilen parolaya ML güç tahmini, entropi, tahmini kırılma süresi,
                      P1-P5 politika uyum tablosu, kara-liste kontrolü ve öneriler.
  2) Külliyat Analizi: 500.000 parolalık RockYou örnekleminden elde edilen politika
                      etkinliği bulguları ve model karşılaştırma figürleri.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# kod/ortak.py'yi içe aktarmak için yol ekle
KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "kod"))
import ortak  # noqa: E402

from zxcvbn import zxcvbn  # noqa: E402

VERI = KOK / "kod" / "data"
SONUC = KOK / "sonuclar"
MODEL = KOK / "model"
SINIF_AD = {0: "Zayıf", 1: "Orta", 2: "Güçlü"}
SINIF_RENK = {0: "#ef4444", 1: "#f59e0b", 2: "#22c55e"}


@st.cache_resource
def yukle():
    pipe = joblib.load(MODEL / "tfidf_pipeline.pkl") if (MODEL / "tfidf_pipeline.pkl").exists() else None
    bl_path = VERI / "blocklist_top10k.txt"
    blocklist = set()
    if bl_path.exists():
        blocklist = {s.strip().lower() for s in bl_path.read_text(encoding="utf-8").splitlines() if s.strip()}
    return pipe, blocklist


def ml_tahmin(pipe, pw):
    if pipe is None:
        return None
    etiket = int(pipe.predict([pw])[0])
    proba = pipe.predict_proba([pw])[0]
    return etiket, proba


def _api_key():
    import os
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k.strip()
    env = KOK / "kod" / ".env"
    if env.exists():
        for s in env.read_text(encoding="utf-8").splitlines():
            if s.strip().startswith("GEMINI_API_KEY"):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    return None


@st.cache_data(show_spinner=False)
def gemini_gorus(pw: str):
    """Girilen parola için Gemini'nin sıfır-atış güç görüşü. Anahtar/SDK yoksa None."""
    key = _api_key()
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = ("Bir parolanın gücünü değerlendiriyorsun. Aşağıdaki parolayı yalnızca tek "
                  "kelimeyle sınıflandır: zayif, orta veya guclu. Başka hiçbir şey yazma.\n"
                  f"Parola: {pw}\nYanıt:")
        for m in ["gemini-flash-latest", "gemini-2.5-flash"]:
            try:
                r = client.models.generate_content(model=m, contents=prompt)
                return (r.text or "").strip()
            except Exception:
                continue
    except Exception:
        return None
    return None


def parola_analizi(pipe, blocklist):
    st.subheader("🔐 Parola Analizi")
    pw = st.text_input("Bir parola girin", type="password", placeholder="örn. Tr0ub4dor&3")
    if not pw:
        st.info("Analiz için bir parola girin. Parolanız hiçbir yere gönderilmez; tamamen yerelde işlenir.")
        return

    z = zxcvbn(pw)
    cts = z["crack_times_seconds"]
    kt_yavas = float(cts["offline_slow_hashing_1e4_per_second"])
    kt_hizli = float(cts["offline_fast_hashing_1e10_per_second"])
    sh = ortak.shannon_entropi(pw)
    ide = ortak.ideal_entropi(pw)

    c1, c2, c3 = st.columns(3)
    ml = ml_tahmin(pipe, pw)
    if ml:
        etiket, proba = ml
        c1.metric("ML Güç Tahmini", SINIF_AD[etiket], f"%{proba[etiket]*100:.0f} güven")
    c2.metric("zxcvbn Skoru", f"{z['score']} / 4")
    c3.metric("Tahmini Kırılma (bcrypt)", ortak.sure_okunabilir(kt_yavas))
    st.caption(f"Kırılma süresi saldırgan hızına bağlıdır — yavaş özet (bcrypt, ~10⁴/sn): "
               f"{ortak.sure_okunabilir(kt_yavas)} · hızlı GPU (MD5/SHA1, ~10¹⁰/sn): "
               f"{ortak.sure_okunabilir(kt_hizli)}.")

    c4, c5, c6 = st.columns(3)
    c4.metric("Uzunluk", len(pw))
    c5.metric("Shannon Entropi", f"{sh:.1f} bit")
    c6.metric("İdeal Entropi", f"{ide:.1f} bit")

    if ml:
        st.caption("Sınıf olasılıkları")
        st.bar_chart(pd.DataFrame({"Olasılık": proba}, index=[SINIF_AD[i] for i in range(3)]))

    # Politika uyum tablosu
    st.markdown("##### Politika Uyumu")
    uyum = ortak.politika_uyum(pw, blocklist)
    satir = []
    for kod, ad, _ in ortak.POLITIKALAR:
        satir.append({"Politika": kod, "Açıklama": ad, "Sonuç": "✅ Uygun" if uyum[kod] else "❌ Uygun değil"})
    st.dataframe(pd.DataFrame(satir), hide_index=True, use_container_width=True)

    # Kara-liste
    if pw.lower() in blocklist:
        st.error("⚠️ Bu parola en yaygın 10.000 sızdırılmış parola arasında! Hemen değiştirin.")

    # Öneriler
    oneri = []
    if len(pw) < 12:
        oneri.append("Uzunluğu **en az 12 karaktere** çıkarın (uzunluk gücü en çok artıran etkendir).")
    if ortak.kullanilan_sinif_sayisi(pw) < 3:
        oneri.append("Büyük/küçük harf, rakam ve sembolleri **karıştırın**.")
    if ortak.ardisik_var(pw) or ortak.tekrar_var(pw) or ortak.klavye_yuruyusu_var(pw):
        oneri.append("`123`, `aaa`, `qwerty` gibi **tahmin edilebilir örüntülerden** kaçının.")
    if ortak.yil_var(pw):
        oneri.append("Doğum yılı / tarih gibi **kişisel bilgileri** kullanmayın.")
    if oneri:
        st.markdown("##### Öneriler\n" + "\n".join(f"- {o}" for o in oneri))
    else:
        st.success("Bu parola incelenen ölçütlerin tamamını karşılıyor.")

    # Gemini (büyük dil modeli) görüşü — anahtar varsa
    if _api_key():
        with st.expander("🤖 Büyük dil modeli (Gemini) görüşü"):
            with st.spinner("Gemini değerlendiriyor ..."):
                g = gemini_gorus(pw)
            if g:
                st.write(f"**Gemini değerlendirmesi:** {g}")
                st.caption("Karşılaştırma amaçlıdır; tek kelimelik sıfır-atış sınıflandırma.")
            else:
                st.caption("Gemini yanıtı alınamadı.")


def kulliyat_analizi():
    st.subheader("📊 Külliyat Analizi (500.000 gerçek parola — RockYou)")
    ozet_path = SONUC / "politika_ozet.csv"
    if ozet_path.exists():
        ozet = pd.read_csv(ozet_path)
        st.markdown("##### Politika Etkinlik Özeti")
        gosterim = ozet[["politika", "aciklama", "uyum_orani",
                         "yaygin_engelleme_orani", "artik_tahmin_orani",
                         "medyan_ideal_entropi", "medyan_kirilma_okunabilir"]].copy()
        gosterim.columns = ["Politika", "Açıklama", "Uyum", "Yaygın Engelleme",
                            "Artık Tahmin", "Medyan Entropi (bit)", "Medyan Kırılma"]
        st.dataframe(gosterim, hide_index=True, use_container_width=True)

    figs = [
        ("fig_politika_uyum.png", "Kullanılabilirlik–Güvenlik Dengesi"),
        ("fig_politika_artik.png", "Politikayı Geçen Parolalarda Artık Tahmin Edilebilirlik"),
        ("fig_entropi_dagilim.png", "Entropi Dağılımı"),
        ("fig_kirilma_cdf.png", "Tahmini Kırılma Süresi (Birikimli)"),
        ("fig_model_f1.png", "Model Karşılaştırması (Makro F1)"),
        ("fig_oznitelik_onem.png", "Öznitelik Önemi"),
    ]
    for dosya, baslik in figs:
        p = SONUC / dosya
        if p.exists():
            st.markdown(f"##### {baslik}")
            st.image(str(p), use_container_width=True)

    # LLM karşılaştırması (varsa)
    llm_metr = SONUC / "llm_metrics.csv"
    llm_fig = SONUC / "fig_model_vs_llm.png"
    if llm_metr.exists() or llm_fig.exists():
        st.markdown("##### Büyük Dil Modeli (Gemini) Karşılaştırması")
        if llm_metr.exists():
            st.dataframe(pd.read_csv(llm_metr), hide_index=True, use_container_width=True)
        if llm_fig.exists():
            st.image(str(llm_fig), use_container_width=True)


def main():
    st.set_page_config(page_title="Parola Politikası Analiz Aracı", page_icon="🔐", layout="wide")
    st.title("🔐 Parola Politikası Analiz Aracı")
    st.caption("Makine öğrenmesi tabanlı parola gücü değerlendirmesi ve politika etkinlik analizi — "
               "Ferhat KÜTEN, Ahmet Nusret ÖZALP · Kastamonu Üniversitesi")
    pipe, blocklist = yukle()
    if pipe is None:
        st.warning("Model bulunamadı. Önce `python kod/03_model_egitim.py` çalıştırın.")
    sekme1, sekme2 = st.tabs(["Parola Analizi", "Külliyat Analizi"])
    with sekme1:
        parola_analizi(pipe, blocklist)
    with sekme2:
        kulliyat_analizi()


if __name__ == "__main__":
    main()
