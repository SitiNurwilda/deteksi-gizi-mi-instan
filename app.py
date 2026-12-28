import re
import hashlib
import math
from pathlib import Path
from io import BytesIO
from collections import Counter

import cv2
import easyocr
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

CONF = 0.25
L640, T640 = 640, 640   # samakan dengan "Ukuran gambar latih" di notebook

st.set_page_config(page_title="Cek klaim gizi mi instan", page_icon="🍜", layout="wide")


@st.cache_resource
def muat_model(lokasi):
    return YOLO(lokasi), easyocr.Reader(["id", "en"], gpu=False)


# ---------- fungsi pembacaan (sama dengan notebook) ----------
ANGKA = r"(\d+(?:[.,]\d+)?)"

def ke_float(s):
    return float(s.replace(",", "."))

def ambil_angka(teks):
    """Nama gizi sudah ditentukan kelas YOLO, jadi regex hanya mengambil angka."""
    t = teks.lower()
    # huruf di dalam angka yang diikuti satuan: "8oomg" -> "800mg", "12s0m9" -> "1250m9"
    t = re.sub(r"(?<![a-z])\d[\dosil|]*(?=\s*(?:mg|m9|rng|g(?![a-z])))",
               lambda m: m.group().translate(str.maketrans("osil|", "05111")), t)
    t = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", t)                   # buang %AKG
    t = re.sub(r"(?<=\d)\s*([.,])\s*(?=\d)", r"\1", t)           # "1 , 5" -> "1,5"
    t = re.sub(r"(?<![a-z])o(?=\s*(?:mg|g|[.,]\d|$))", "0", t)    # huruf o -> angka 0
    t = re.sub(r"(?<=\d)\s+9(?![\d.,])", " g", t)                 # "20 9" : g terbaca 9
    return t

def angka_gram(token, sisa):
    # "1,59" tanpa satuan sesudahnya : 9 terakhir dianggap huruf g
    if len(token) > 1 and token.endswith("9") and not re.match(r"\s*(g|ml)", sisa):
        token = token[:-1]
    return ke_float(token)

def baca_takaran(teks):                       # hasil: (nilai, satuan)
    t = ambil_angka(teks)
    semua = (list(re.finditer(ANGKA + r"(?=\s*(?:g|ml|gram|gr)(?![a-z]))", t))
             or list(re.finditer(ANGKA, t)))
    if not semua:
        return None, None
    m = semua[-1]                             # angka terakhir: "1 bungkus (20 g)" -> 20
    return angka_gram(m.group(1), t[m.end():]), "ml" if re.search(r"\d\s*ml", t) else "g"

def baca_lemak_g(teks):
    t = ambil_angka(teks)
    m = re.search(ANGKA + r"(?=\s*g(?![a-z]))", t) or re.search(ANGKA, t)   # utamakan angka + g
    return angka_gram(m.group(1), t[m.end():]) if m else None

def baca_natrium_mg(teks):
    t = re.sub(r"(?<![\d.,])([1-9])[.,](\d{3})(?!\d)", r"\1\2", ambil_angka(teks))   # 1.000
    m = re.search(ANGKA + r"(?=\s*(?:mg|m9|rng))", t) or re.search(ANGKA, t)   # utamakan angka + mg
    return ke_float(m.group(1)) if m else None

# batas per 100 g (gram), sesuai Tabel 2.1
ATURAN = {
    "Lemak Jenuh": [(0.1, "Bebas"), (1.5, "Rendah")],
    "Natrium":     [(0.005, "Bebas"), (0.04, "Sangat Rendah"), (0.12, "Rendah")],
}

def klaim(nutrien, gram_per_saji, takaran):
    if gram_per_saji is None or not takaran:
        return None, "Tidak terbaca"
    per100 = round(gram_per_saji / takaran * 100, 6)
    for batas, nama in ATURAN[nutrien]:
        if per100 <= batas:
            return per100, f"{nama} {nutrien}"
    return per100, "Tidak memenuhi klaim"

def rapikan_lemak(v):                              # huruf "g" yang terbaca sebagai angka
    if v is None or pd.isna(v):
        return v
    s = f"{v:g}"
    if "." in s and len(s.split(".")[1]) == 2 and s[-1] in "1689":
        return float(s[:-1])                       # 4.58 -> 4.5
    if v >= 20:
        if s[-1] in "01689":
            s = s[:-1]                             # 48 -> 4
        v = float(s)
        if v >= 20 and s.endswith("5"):
            v /= 10                                # 45 -> 4.5
    return v


clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
kecilkan = lambda f: cv2.resize(f, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
CARA = [(lambda c: c, 1.0),
        (lambda c: c, 2.0),
        (kecilkan, 1.0),
        (lambda c: clahe.apply(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)), 1.0),
        (lambda c: cv2.copyMakeBorder(c, 30, 30, 30, 30, cv2.BORDER_REPLICATE), 1.5)]


def suara(nilai):
    ada = [v for v in nilai if v is not None]
    return Counter(ada).most_common(1)[0][0] if ada else None


def potong(img, yolo, conf=CONF):
    """Deteksi di gambar 640, potong dari foto asli."""
    kecil = cv2.resize(img, (L640, T640), interpolation=cv2.INTER_AREA)
    sx, sy = img.shape[1] / L640, img.shape[0] / T640
    r = yolo.predict(kecil, conf=conf, verbose=False)[0]
    kotak = {}
    for b in r.boxes:
        k, c = r.names[int(b.cls)], float(b.conf)
        if k not in kotak or c > kotak[k][0]:
            kotak[k] = (c, *b.xyxy[0].tolist())
    hasil, detail = {}, {}
    for k, (c, x1, y1, x2, y2) in kotak.items():
        x1, x2, y1, y2 = int(x1 * sx), int(x2 * sx), int(y1 * sy), int(y2 * sy)
        x1, x2 = max(0, x1), min(img.shape[1], x2)
        y1, y2 = max(0, y1), min(img.shape[0], y2)
        dx = int((x2 - x1) * 0.05)
        p = img[y1:y2, max(x1 - dx, 0):x2 + dx]
        if p.size:
            hasil[k] = p
            detail[k] = (c, x1, y1, x2, y2)
    return hasil, detail


def baca(pot, reader):
    bersih = lambda s: re.sub(r"(?<=\d)\s+[09](?![\d.,])", " g", s or "")
    semua = []
    for olah, mag in CARA:
        teks = {}
        for k, p in pot.items():
            h = sorted(reader.readtext(olah(p), mag_ratio=mag), key=lambda h: h[0][0][0])
            teks[k] = " ".join(t[1] for t in h)
        takaran, satuan = baca_takaran(bersih(teks.get("Takaran Saji")))
        lemak = rapikan_lemak(baca_lemak_g(bersih(teks.get("Lemak Jenuh"))))
        natrium = baca_natrium_mg(teks.get("Natrium", ""))
        semua.append((takaran, lemak, natrium, satuan))
    return [suara(kolom) for kolom in zip(*semua)]


# ---------- tampilan ----------
st.markdown("""
<style>
.stApp {background: #eff6ff; color: #142c4d;}
[data-testid="stSidebar"] {background: #dbeafe;}
[data-testid="stSidebar"] * {color: #163e70;}
h1,h2,h3 {color: #164e91 !important;}
[data-testid="stHeader"] {background: #eff6ff;}
[data-testid="stFileUploaderDropzone"] {background: #e0edff; border: 2px dashed #6095d5; border-radius: 14px;}
[data-testid="stNumberInput"] input {color: #153d6b; background: #ffffff;}
[data-testid="stExpander"] {background: #ffffff; border-radius: 12px;}
.stButton button {background: #175bb5; color: white; border-radius: 10px;}
.hero {background: linear-gradient(115deg,#123c85,#2389db); color: white; padding: 25px; border-radius: 18px; margin-bottom: 20px;}
.hero h1 {color: white !important; margin: 0; padding: 0;}
.hero p {color: #e5f2ff; margin-bottom: 0;}
</style>
<div class="hero"><h1>🍜 Cek Klaim Gizi Mi Instan</h1>
<p>Deteksi informasi nilai gizi dengan YOLOv8n dan EasyOCR</p></div>
""", unsafe_allow_html=True)

st.sidebar.header("Pengaturan")
lokasi_input = st.sidebar.text_input("Lokasi file model (.pt)", "best.pt")
conf = st.sidebar.slider("Confidence YOLO", 0.05, 0.95, float(CONF), 0.05)
st.sidebar.divider()
st.sidebar.subheader("Aturan status")
st.sidebar.markdown("""
- **Memenuhi klaim:** kedua komponen memenuhi salah satu kategori klaim yang diuji.
- **Tidak memenuhi klaim:** minimal satu komponen tidak memenuhi klaim.
- **Tidak terbaca:** data belum lengkap atau satuan takaran belum sesuai.
""")
with st.sidebar.expander("Batas kandungan per 100 g"):
    for nutrien, aturan in ATURAN.items():
        st.write(f"**{nutrien}**")
        for batas, nama in aturan:
            st.write(f"{nama}: ≤ {batas:g} g")
    st.caption("Batas numerik mengikuti kode penelitian asli.")

st.write("Unggah foto atau ambil gambar tabel informasi nilai gizi pada kemasan mi instan.")
mode = st.radio("Sumber foto", ["📁 Unggah foto", "📷 Kamera"], horizontal=True)
if mode == "📁 Unggah foto":
    berkas = st.file_uploader("Pilih foto kemasan", type=["jpg", "jpeg", "png", "webp"])
else:
    berkas = st.camera_input("Ambil foto label informasi nilai gizi")
if berkas is None:
    st.info("Pastikan tulisan pada label terlihat jelas, tidak terpotong, dan minim pantulan cahaya.")
    st.stop()

lokasi = Path(lokasi_input).expanduser()
if not lokasi.is_absolute():
    lokasi = Path(__file__).resolve().parent / lokasi
if not lokasi.is_file():
    st.error(f"File model tidak ditemukan: {lokasi}. Masukkan best.pt hasil pelatihan ke folder app.py.")
    st.stop()
raw = berkas.getvalue()
kunci = (hashlib.sha256(raw).hexdigest(), str(lokasi.resolve()), lokasi.stat().st_mtime_ns, conf)
if st.session_state.get("kunci_analisis") != kunci:
    try:
        foto = ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
        img = cv2.cvtColor(np.array(foto), cv2.COLOR_RGB2BGR)
        with st.spinner("Mendeteksi dan membaca informasi nilai gizi..."):
            yolo, reader = muat_model(str(lokasi.resolve()))
            pot, detail = potong(img, yolo, conf)
            takaran, lemak, natrium, satuan = baca(pot, reader) if pot else (None, None, None, None)
        st.session_state["hasil_analisis"] = (img, pot, detail, takaran, lemak, natrium, satuan)
        for key, val in [("edit_takaran", takaran), ("edit_lemak", lemak), ("edit_natrium", natrium)]:
            st.session_state[key] = float(val) if val is not None and math.isfinite(float(val)) and val >= 0 else None
        st.session_state["edit_satuan"] = satuan if satuan in ("g", "ml") else "Belum diketahui"
        st.session_state["kunci_analisis"] = kunci
    except Exception as e:
        st.error(f"Analisis gagal: {e}")
        st.stop()

img, pot, detail, takaran, lemak, natrium, satuan = st.session_state["hasil_analisis"]
kiri, kanan = st.columns(2, gap="large")
with kiri:
    st.subheader("1. Hasil deteksi YOLO")
    gambar = img.copy()
    skala = max(0.5, gambar.shape[1] / 1100)
    tebal = max(2, round(skala * 2))
    warna = {"Takaran Saji": (170, 90, 20), "Lemak Jenuh": (225, 65, 35), "Natrium": (190, 160, 0)}
    for nama, (c, x1, y1, x2, y2) in detail.items():
        w = warna.get(nama, (200, 80, 30))
        cv2.rectangle(gambar, (x1, y1), (x2, y2), w, tebal)
        teks = f"{nama} {c:.2f}"
        (tw, th), bl = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal)
        yy = max(th + bl + 4, y1)
        cv2.rectangle(gambar, (x1, yy-th-bl-4), (min(gambar.shape[1]-1,x1+tw+8), yy), w, -1)
        cv2.putText(gambar, teks, (x1+4, yy-bl-2), cv2.FONT_HERSHEY_SIMPLEX, skala, (255,255,255), tebal, cv2.LINE_AA)
    st.image(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB), use_container_width=True)
    if not pot:
        st.warning("Objek belum terdeteksi. Coba foto lebih jelas atau isi angka secara manual.")
    for nama in ("Takaran Saji", "Lemak Jenuh", "Natrium"):
        if nama in pot:
            with st.expander(f"{nama} — confidence {detail[nama][0]:.2f}"):
                st.image(cv2.cvtColor(pot[nama], cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            st.caption(f"{nama}: belum terdeteksi.")

with kanan:
    st.subheader("2. Angka hasil OCR (dapat dikoreksi)")
    st.caption("Cocokkan angka dan satuan dengan label asli sebelum menggunakan hasil klasifikasi. Kolom kosong berarti angka belum terbaca.")
    t = st.number_input("Takaran saji", min_value=0.0, value=None, step=1.0, key="edit_takaran")
    u = st.selectbox("Satuan takaran saji", ["Belum diketahui", "g", "ml"], key="edit_satuan")
    l = st.number_input("Lemak jenuh per saji (g)", min_value=0.0, value=None, step=0.1, key="edit_lemak")
    n = st.number_input("Natrium per saji (mg)", min_value=0.0, value=None, step=1.0, key="edit_natrium")
    st.subheader("3. Hasil klasifikasi")
    valid = all(v is not None and math.isfinite(v) and v >= 0 for v in (t,l,n)) and t > 0 and u == "g"
    if not valid:
        st.warning("⚠️ TIDAK TERBACA / DATA BELUM LENGKAP")
        st.write("Lengkapi angka dan pastikan takaran saji dalam gram. Takaran dalam ml tidak langsung dikonversi ke gram.")
    elif l > t or n/1000 > t:
        st.warning("⚠️ DATA PERLU DIPERIKSA")
        st.write("Kandungan per saji melebihi berat takaran saji. Periksa kembali angka hasil OCR.")
    else:
        pl, kl = klaim("Lemak Jenuh", l, t)
        pn, kn = klaim("Natrium", n/1000, t)
        gagal = [nama for nama,k in [("Lemak Jenuh",kl),("Natrium",kn)] if k == "Tidak memenuhi klaim"]
        if gagal:
            st.error("⚠️ TIDAK MEMENUHI KLAIM")
        else:
            st.success("✅ MEMENUHI KLAIM")
        st.table(pd.DataFrame([
            {"Komponen":"Lemak Jenuh", "Per saji":f"{l:g} g", "Per 100 g":f"{pl:.3f} g", "Kategori":kl},
            {"Komponen":"Natrium", "Per saji":f"{n:g} mg", "Per 100 g":f"{pn*1000:.3f} mg", "Kategori":kn},
        ]).set_index("Komponen"))
        for nama, kat in [("Lemak Jenuh",kl),("Natrium",kn)]:
            st.markdown(f"**{nama}:** {kat} berdasarkan batas kandungan yang diuji.")
        if gagal:
            st.warning("Peringatan: " + " dan ".join(gagal) + " tidak memenuhi batas klaim yang diuji. Perhatikan jumlah dan frekuensi konsumsi serta asupan gizi dari makanan lainnya.")
        else:
            st.info("Kedua komponen memenuhi kategori klaim yang diuji. Tetap perhatikan jumlah konsumsi dan kebutuhan gizi harian.")
        with st.expander("Lihat perhitungan per 100 g"):
            st.write(f"Lemak jenuh: {l:g} / {t:g} × 100 = {pl:.6g} g")
            st.write(f"Natrium: {n:g} / {t:g} × 100 = {pn*1000:.6g} mg")
        st.caption("Klasifikasi ini berdasarkan batas numerik penelitian, bukan penilaian keamanan pangan atau verifikasi seluruh persyaratan hukum klaim produk.")
st.divider()
st.caption("YOLOv8n • EasyOCR • Sistem klasifikasi informasi nilai gizi mi instan")
