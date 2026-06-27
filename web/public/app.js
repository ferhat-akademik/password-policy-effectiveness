// Parola Politikası Analiz Aracı — frontend mantığı.
// Statik sayfa, /analiz yoluna POST atar (Firebase Hosting -> Cloud Run rewrite).
const API = "/analiz";
const RENK = { "Zayıf": "#ef4444", "Orta": "#f59e0b", "Güçlü": "#22c55e", "—": "#9ca3af" };

const $ = (id) => document.getElementById(id);

async function analiz(pw) {
  pw = (pw || "").trim();
  if (!pw) return;
  $("pw").value = pw;
  $("sonuc").style.display = "none";
  $("yuk").style.display = "block";
  try {
    const r = await fetch(API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parola: pw }),
    });
    const d = await r.json();
    render(d);
  } catch (e) {
    $("yuk").textContent = "Hata: API'ye ulaşılamadı.";
  }
}

function rozet(el, etiket) {
  el.textContent = etiket;
  el.style.background = RENK[etiket] || "#9ca3af";
}

function render(d) {
  $("yuk").style.display = "none";
  $("sonuc").style.display = "block";

  // ML kartı
  rozet($("ml_rozet"), d.ml.etiket);
  $("ml_bar").style.width = Math.round(d.ml.olasilik * 100) + "%";
  $("ml_bar").style.background = RENK[d.ml.etiket];
  $("ml_olasilik").textContent = "Güven: %" + (d.ml.olasilik * 100).toFixed(0) +
    "  (zayıf %" + (d.ml.dagilim[0] * 100).toFixed(0) +
    " · orta %" + (d.ml.dagilim[1] * 100).toFixed(0) +
    " · güçlü %" + (d.ml.dagilim[2] * 100).toFixed(0) + ")";

  // Gemini kartı
  const g = d.gemini ? d.gemini.etiket : "—";
  rozet($("llm_rozet"), g);
  $("llm_ham").textContent = d.gemini ? ("Yanıt: " + d.gemini.ham) : "Gemini yanıtı yok (anahtar tanımlı değil).";

  // Uyum satırı
  const u = $("uyum");
  if (d.gemini) {
    if (g === d.ml.etiket) { u.textContent = "✓ İki model de aynı değerlendirmede: " + g; u.style.color = "#16a34a"; }
    else { u.textContent = "⚠ Uyuşmazlık — ML: " + d.ml.etiket + "  /  Gemini: " + g; u.style.color = "#b45309"; }
  } else { u.textContent = ""; }

  // Metrikler
  $("m_uz").textContent = d.uzunluk;
  $("m_sh").textContent = d.entropi.shannon + " bit";
  $("m_id").textContent = d.entropi.ideal + " bit";
  $("m_zx").textContent = (d.zxcvbn_skor === null ? "—" : d.zxcvbn_skor + " / 4");
  $("m_kir").textContent = d.kirilma.yavas;
  $("kir_not").textContent =
    "Tahmini kırılma süresi saldırganın hızına bağlıdır — yavaş özet (bcrypt, ~10⁴ deneme/sn): " +
    d.kirilma.yavas + "  ·  hızlı GPU (MD5/SHA1, ~10¹⁰ deneme/sn): " + d.kirilma.hizli + ".";

  // Politikalar
  const tb = $("pol"); tb.innerHTML = "";
  d.politikalar.forEach((p) => {
    const tr = document.createElement("tr");
    const sonuc = p.uygun ? "✔ Uygun" : "✗ Uygun değil";
    tr.innerHTML = `<td><b>${p.kod}</b></td><td>${p.ad}</td>` +
      `<td style="text-align:center" class="${p.uygun ? "ok" : "no"}">${sonuc}</td>`;
    tb.appendChild(tr);
  });

  // Kara-liste
  const uy = $("uyari");
  if (d.blocklist) { uy.style.display = "block"; uy.textContent = "⚠ Bu parola en yaygın 10.000 sızdırılmış parola arasında! Hemen değiştirin."; }
  else { uy.style.display = "none"; }

  // Öneriler
  const o = $("oneri"), ol = $("oneri_list"); ol.innerHTML = "";
  if (d.oneriler && d.oneriler.length) {
    o.style.display = "block";
    d.oneriler.forEach((t) => { const li = document.createElement("li"); li.textContent = t; ol.appendChild(li); });
  } else { o.style.display = "none"; }
}

$("btn").addEventListener("click", () => analiz($("pw").value));
$("pw").addEventListener("keydown", (e) => { if (e.key === "Enter") analiz($("pw").value); });
document.querySelectorAll(".chip").forEach((c) =>
  c.addEventListener("click", () => analiz(c.dataset.pw)));
