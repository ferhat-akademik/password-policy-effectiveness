"""
08_ekran_goruntusu.py — Web aracından senaryo ekran görüntüleri.

Canlı statik arayüzü (Firebase) Playwright (headless Chromium) ile açar, farklı parola
senaryolarını çalıştırır ve sonuç panelinin ekran görüntüsünü alır. ML modelimiz ile
Modelimiz ile Gemini'nin yan yana değerlendirmesi yakalanır.

Çıktılar:
  sonuclar/fig_demo_1.png .. fig_demo_4.png  (tekil)
  sonuclar/fig_demo_senaryolar.png           (2x2 montaj)

Kullanım:
  python 08_ekran_goruntusu.py [BASE_URL]
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

KOD = Path(__file__).resolve().parent
SONUC = KOD.parent / "sonuclar"
BASE = sys.argv[1] if len(sys.argv) > 1 else "https://parola-politika-analizi-fk-26.web.app"

SENARYOLAR = [
    ("123456", "Senaryo 1 — cok yaygin / kara-listede"),
    ("Yaz2021!", "Senaryo 2 — kompozisyon kuralini saglar"),
    ("correcthorsebatterystaple", "Senaryo 3 — uzun parola (passphrase)"),
    ("Xk9#mL2$pQvR7!", "Senaryo 4 — rastgele guclu parola"),
]


def yakala():
    yollar = []
    with sync_playwright() as p:
        tarayici = p.chromium.launch()
        sayfa = tarayici.new_page(viewport={"width": 980, "height": 1400}, device_scale_factor=2)
        for i, (pw, _) in enumerate(SENARYOLAR, 1):
            sayfa.goto(BASE, wait_until="networkidle")
            sayfa.fill("#pw", pw)
            sayfa.click("#btn")
            # Gemini yaniti gelene kadar bekle (rozet '—' degil)
            try:
                sayfa.wait_for_function(
                    "document.getElementById('llm_rozet') && "
                    "document.getElementById('llm_rozet').textContent.trim() !== '—'",
                    timeout=25000)
            except Exception:
                sayfa.wait_for_selector("#sonuc", state="visible", timeout=10000)
            sayfa.wait_for_timeout(600)
            yol = SONUC / f"fig_demo_{i}.png"
            sayfa.locator(".panel").screenshot(path=str(yol))
            yollar.append(yol)
            print(f"  + {yol.name}  ({pw})")
        tarayici.close()
    return yollar


def montaj(yollar):
    imgs = [Image.open(y).convert("RGB") for y in yollar]
    W = min(im.width for im in imgs)
    basliklar = [s[1] for s in SENARYOLAR]
    bant = 34  # baslik bandi
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    # her gorseli W'ye olcekle + ust baslik bandi ekle
    hazir = []
    for im, bas in zip(imgs, basliklar):
        h = int(im.height * W / im.width)
        im2 = im.resize((W, h))
        kanvas = Image.new("RGB", (W, h + bant), "white")
        d = ImageDraw.Draw(kanvas)
        d.rectangle([0, 0, W, bant], fill="#2c7fb8")
        d.text((12, 7), bas, fill="white", font=font)
        kanvas.paste(im2, (0, bant))
        hazir.append(kanvas)
    satir_h = max(h.height for h in hazir)
    grid = Image.new("RGB", (W * 2 + 30, satir_h * 2 + 30), "white")
    konum = [(0, 0), (W + 30, 0), (0, satir_h + 30), (W + 30, satir_h + 30)]
    for im, (x, y) in zip(hazir, konum):
        grid.paste(im, (x, y))
    out = SONUC / "fig_demo_senaryolar.png"
    grid.save(out)
    print(f"  + {out.name}  ({grid.width}x{grid.height})")


def main():
    print(f"Hedef: {BASE}")
    yollar = yakala()
    if len(yollar) == 4:
        montaj(yollar)
    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
