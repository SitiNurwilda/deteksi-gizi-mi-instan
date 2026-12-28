import re
from time import perf_counter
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

st.set_page_config(page_title="Cek klaim gizi mi instan", page_icon="🍜", layout="wide", initial_sidebar_state="expanded")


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
    per100 = gram_per_saji / takaran * 100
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


# ---------- antarmuka tiga tahap ----------
st.markdown('''<style>
.stApp, [data-testid="stHeader"] {background:#edf5ff;color:#123052;}
[data-testid="stSidebar"] {background:#dbeafe;}
[data-testid="stSidebar"] * {color:#163e70;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1rem;}
.block-container {padding:4rem 2rem 0.7rem;max-width:none;width:100%;}
[data-testid="stVerticalBlock"] {gap:0.55rem;}
[data-testid="stHorizontalBlock"] {gap:1rem;}
h1,h2,h3 {color:#164e91!important;padding:0.15rem 0!important;}
h2 {font-size:1.35rem!important;}
.hero {background:linear-gradient(110deg,#103a82,#176ac0,#2389db);color:white;padding:12px 20px;border-radius:12px;}
.hero h1 {color:white!important;font-size:clamp(1.1rem,2vw,1.7rem);margin:0;padding:0!important;line-height:1.25;}
.hero p {color:#e5f2ff;margin:3px 0 0;font-size:0.86rem;}
[data-testid="stFileUploaderDropzone"] {background:#dcecff;border:2px dashed #6095d5;border-radius:12px;}
[data-testid="stExpander"] {background:#f7fbff;border:1px solid #bdd7f6;border-radius:8px;}
.stButton button {background:#175bb5;color:white;border-radius:8px;min-height:2rem;padding:0.25rem 0.8rem;}
[data-testid="stMetric"] {background:#dcecff;border:1px solid #bdd7f6;border-radius:10px;padding:8px 12px;}
[data-testid="stMetricValue"] {font-size:1.35rem;}
[data-testid="stCaptionContainer"] p {font-size:0.78rem;margin:0;}
[data-testid="stTable"] table {margin:0;font-size:0.85rem;}
[data-testid="stTable"] th,[data-testid="stTable"] td {padding:0.32rem 0.45rem!important;}
[data-testid="stTable"] th {background:#d5e8ff;color:#163e70;}
[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] input {font-size:0.92rem;}
[data-testid="stAlert"] {padding:0.5rem 0.75rem;border-radius:8px;}
.risk {background:#e0edff;border-left:4px solid #2571c7;border-radius:7px;padding:8px 11px;margin:4px 0;font-size:0.86rem;line-height:1.35;color:#16395f;}
.risk strong {color:#124a88;}
@media(max-width:800px){.block-container{padding:4rem 1rem 1rem;}.hero h1{font-size:1.25rem;}}
</style><div class="hero"><h1>🍜 Cek Klaim Gizi Mi Instan Berdasarkan FAO</h1><p>🥢 Deteksi informasi nilai gizi • Ekstraksi numerik • Klasifikasi klaim</p></div>''', unsafe_allow_html=True)

if 'halaman' not in st.session_state:
    st.session_state.halaman = 1
if 'nomor_input' not in st.session_state:
    st.session_state.nomor_input = 0

def pindah(n):
    st.session_state.halaman = n

def ulang():
    st.session_state.halaman = 1
    st.session_state.nomor_input += 1
    for k in ('hasil_deteksi','hasil_ocr','edit_takaran','edit_lemak','edit_natrium','edit_satuan','konfirmasi'):
        st.session_state.pop(k, None)

hal = st.session_state.halaman
st.progress(hal / 3, text=f"Tahap {hal} dari 3 — " + {1:'Masukan citra',2:'Hasil deteksi',3:'Ekstraksi dan klasifikasi'}[hal])
st.sidebar.header('🍜 Ambang batas klaim FAO')
st.sidebar.caption('Acuan FAO/WHO Codex CXG 23-1997 — ambang numerik penelitian per 100 g.')
st.sidebar.markdown("""| Komponen / klaim | Batas (g) |
|---|---:|
| Lemak jenuh: Bebas | ≤ 0,1 |
| Lemak jenuh: Rendah | ≤ 1,5 |
| Natrium: Bebas | ≤ 0,005 |
| Natrium: Sangat rendah | ≤ 0,04 |
| Natrium: Rendah | ≤ 0,12 |""")
st.sidebar.caption('Di atas batas tertinggi: tidak memenuhi klaim.')
st.sidebar.markdown('[Sumber FAO/WHO Codex](https://www.fao.org/input/download/standards/351/CXG_023e.pdf)')
with st.sidebar.expander('⚙️ Pengaturan model'):
    lokasi_input = st.text_input('Lokasi file model (.pt)', 'best.pt')
    conf = st.slider('Confidence YOLO', 0.05, 0.95, float(CONF), 0.05)
    st.caption('Berlaku saat memulai deteksi baru.')
with st.sidebar.expander('📋 Aturan status'):
    st.write('Memenuhi klaim: kedua komponen memenuhi ambang numerik. Tidak memenuhi klaim natrium: hanya natrium melebihi ambang. Tidak memenuhi klaim lemak jenuh: hanya lemak jenuh melebihi ambang. Tidak memenuhi klaim keduanya: natrium dan lemak jenuh sama-sama melebihi ambang. Tidak terbaca: data belum lengkap atau satuan tidak sesuai.')

if hal == 1:
    st.subheader('📸 1. Masukan citra label gizi')
    a,b = st.columns([3,2],gap='large')
    with a:
        mode = st.radio('Sumber foto',['Unggah foto','Kamera'],horizontal=True,key=f'mode_{st.session_state.nomor_input}')
        if mode == 'Unggah foto':
            berkas = st.file_uploader('Pilih foto kemasan',type=['jpg','jpeg','png','webp'],key=f'file_{st.session_state.nomor_input}')
        else:
            st.caption('Izinkan akses kamera. Arahkan kamera ke label dan pastikan fokus tajam. Fokus otomatis bergantung pada perangkat dan browser.')
            berkas = st.camera_input('Ambil foto label',key=f'cam_{st.session_state.nomor_input}')
    with b:
        st.markdown('**Petunjuk pengambilan foto**')
        st.info('Ambil dari jarak dekat dengan kamera menghadap lurus ke label. Pastikan tulisan tajam, tidak terpotong dan minim pantulan cahaya.')
        st.markdown('**Alur sistem**  \n1. Masukkan foto  \n2. Deteksi tiga objek  \n3. Koreksi angka dan lihat klaim')
        if berkas is not None:
            try:
                preview = ImageOps.exif_transpose(Image.open(BytesIO(berkas.getvalue()))).convert('RGB')
                thumb = preview.copy(); thumb.thumbnail((420,250))
                st.image(thumb,caption='Pratinjau foto')
            except Exception:
                st.error('Foto tidak dapat dibuka. Pilih foto lain.')
                st.stop()
    if st.button('Mulai deteksi →',disabled=berkas is None,type='primary'):
        lokasi = Path(lokasi_input).expanduser()
        if not lokasi.is_absolute(): lokasi = Path(__file__).resolve().parent / lokasi
        if not lokasi.is_file():
            st.error('File bobot model tidak ditemukan. Pastikan best.pt berada di folder app.py.')
            st.stop()
        try:
            img = cv2.cvtColor(np.array(preview),cv2.COLOR_RGB2BGR)
            with st.spinner('Memuat model dan mendeteksi objek...'):
                awal = perf_counter()
                yolo, reader = muat_model(str(lokasi.resolve()))
                muat = perf_counter()-awal
                awal = perf_counter()
                pot, detail = potong(img,yolo,conf)
                durasi = perf_counter()-awal
            st.session_state.hasil_deteksi = dict(img=img,pot=pot,detail=detail,durasi=durasi,muat=muat,lokasi=str(lokasi.resolve()),conf=conf)
            st.session_state.pop('hasil_ocr',None)
            pindah(2); st.rerun()
        except Exception as e:
            st.error(f'Deteksi gagal: {e}')

elif hal == 2:
    d = st.session_state.hasil_deteksi
    st.subheader('🔍 2. Hasil deteksi objek')
    a,b,c = st.columns(3)
    a.metric('Waktu deteksi',f"{d['durasi']:.3f} detik")
    b.metric('Objek terdeteksi',f"{sum(k in d['detail'] for k in ATURAN.keys() | {'Takaran Saji'})}/3")
    c.metric('Ambang confidence',f"{d['conf']:.2f}")
    st.caption('Waktu deteksi mencakup praproses, inferensi dan pemotongan citra; tidak mencakup pemuatan model atau OCR.')
    gambar=d['img'].copy(); pot=d['pot']; detail=d['detail']
    skala=max(0.5,gambar.shape[1]/1100); tebal=max(2,round(skala*2))
    warna={'Takaran Saji':(170,90,20),'Lemak Jenuh':(225,65,35),'Natrium':(190,160,0)}
    for nama,(c,x1,y1,x2,y2) in detail.items():
        w=warna.get(nama,(200,80,30)); cv2.rectangle(gambar,(x1,y1),(x2,y2),w,tebal)
        teks=f'{nama} {c:.2f}'
        (tw,th),bl=cv2.getTextSize(teks,cv2.FONT_HERSHEY_SIMPLEX,skala,tebal)
        yy=max(th+bl+4,y1)
        cv2.rectangle(gambar,(x1,yy-th-bl-4),(min(gambar.shape[1]-1,x1+tw+8),yy),w,-1)
        cv2.putText(gambar,teks,(x1+4,yy-bl-2),cv2.FONT_HERSHEY_SIMPLEX,skala,(255,255,255),tebal,cv2.LINE_AA)
    a,b=st.columns([3,2],gap='large')
    with a:
        vis=Image.fromarray(cv2.cvtColor(gambar,cv2.COLOR_BGR2RGB)); vis.thumbnail((760,310))
        st.image(vis,caption='Hasil bounding box YOLOv8n')
    with b:
        st.markdown('**Potongan hasil deteksi**')
        for nama in ('Takaran Saji','Lemak Jenuh','Natrium'):
            if nama in pot:
                with st.expander(f'{nama} — confidence {detail[nama][0]:.2f}',expanded=True):
                    crop=Image.fromarray(cv2.cvtColor(pot[nama],cv2.COLOR_BGR2RGB)); crop.thumbnail((440,52)); st.image(crop)
            else: st.warning(f'{nama}: belum terdeteksi.')
    a,b=st.columns(2)
    a.button('← Foto baru',on_click=ulang)
    if b.button('Lanjut ke klasifikasi →',type='primary'):
        try:
            if 'hasil_ocr' not in st.session_state:
                with st.spinner('Membaca angka pada potongan label...'):
                    _,reader=muat_model(d['lokasi']); awal=perf_counter()
                    t,l,n,u=baca(pot,reader) if pot else (None,None,None,None)
                    waktu=perf_counter()-awal
                st.session_state.hasil_ocr=(t,l,n,u,waktu)
                for k,v in [('edit_takaran',t),('edit_lemak',l),('edit_natrium',n)]:
                    st.session_state[k]=float(v) if v is not None and math.isfinite(float(v)) and v>=0 else None
                st.session_state.edit_satuan=u if u in ('g','ml') else 'Belum diketahui'
                st.session_state.konfirmasi=False
            pindah(3); st.rerun()
        except Exception as e: st.error(f'OCR gagal: {e}')

elif hal == 3:
    st.subheader('🥢 3. Ekstraksi numerik dan klasifikasi klaim')
    st.caption(f"Waktu ekstraksi OCR: {st.session_state.hasil_ocr[4]:.3f} detik. Cocokkan hasil pembacaan dengan label asli.")
    a,b=st.columns([0.85,1.65],gap='medium')
    def batalkan_konfirmasi(): st.session_state.konfirmasi=False
    with a:
        st.markdown('**📸 Foto label gizi**')
        vis=Image.fromarray(cv2.cvtColor(st.session_state.hasil_deteksi['img'],cv2.COLOR_BGR2RGB)); vis.thumbnail((650,300))
        st.image(vis)
        with st.expander('Potongan hasil deteksi'):
            for nama,p in st.session_state.hasil_deteksi['pot'].items():
                crop=Image.fromarray(cv2.cvtColor(p,cv2.COLOR_BGR2RGB)); crop.thumbnail((450,65)); st.image(crop,caption=nama)
    with b:
        st.markdown('**✏️ Koreksi angka OCR**')
        c1,c2=st.columns(2)
        t=c1.number_input('Takaran saji',min_value=0.0,value=None,step=1.0,key='edit_takaran',on_change=batalkan_konfirmasi)
        u=c2.selectbox('Satuan',['Belum diketahui','g','ml'],key='edit_satuan',on_change=batalkan_konfirmasi)
        l=c1.number_input('Lemak jenuh (g/saji)',min_value=0.0,value=None,step=0.1,key='edit_lemak',on_change=batalkan_konfirmasi)
        n=c2.number_input('Natrium (mg/saji)',min_value=0.0,value=None,step=1.0,key='edit_natrium',on_change=batalkan_konfirmasi)
        ok=st.checkbox('Angka dan satuan sesuai label asli',key='konfirmasi')
        st.markdown('**Hasil klasifikasi**')
        valid=all(v is not None and math.isfinite(v) and v>=0 for v in (t,l,n)) and t>0 and u=='g'
        if not valid:
            st.warning('TIDAK TERBACA / DATA BELUM LENGKAP')
            st.write('Lengkapi angka dan pastikan takaran saji dalam gram. Satuan ml tidak langsung dikonversi ke gram.')
        elif l+n/1000>t:
            st.warning('DATA PERLU DIPERIKSA: jumlah kandungan melebihi berat takaran saji.')
        else:
            pl,kl=klaim('Lemak Jenuh',l,t); pn,kn=klaim('Natrium',n/1000,t)
            if not ok: st.info('Hasil sementara — konfirmasi angka OCR sebelum menggunakan kesimpulan.')
            st.table(pd.DataFrame([{'Komponen':'Lemak Jenuh','Per saji':f'{l:g} g','Per 100 g':f'{pl:.6g} g','Kategori':kl},{'Komponen':'Natrium','Per saji':f'{n:g} mg','Per 100 g':f'{pn:.6g} g','Kategori':kn}]))
            gagal_l=kl=='Tidak memenuhi klaim'; gagal_n=kn=='Tidak memenuhi klaim'
            if ok:
                if gagal_l and gagal_n:
                    st.error('⚠️ TIDAK MEMENUHI KLAIM KEDUANYA')
                elif gagal_n:
                    st.error('⚠️ TIDAK MEMENUHI KLAIM NATRIUM')
                elif gagal_l:
                    st.error('⚠️ TIDAK MEMENUHI KLAIM LEMAK JENUH')
                else:
                    st.success('✅ MEMENUHI KLAIM')

                st.markdown('**🚦 Analisis risiko dan peringatan dini**')

                pesan_n = ('Tidak memenuhi klaim rendah natrium. Konsumsi berlebihan dapat meningkatkan tekanan darah serta risiko penyakit jantung, stroke, dan gangguan ginjal. Batasi total natrium dari semua makanan hingga kurang dari 2.000 mg/hari untuk orang dewasa (setara sekitar 5 g garam).' if gagal_n else 'Memenuhi ambang numerik klaim natrium yang diuji.')
                pesan_l = ('Tidak memenuhi klaim rendah lemak jenuh. Konsumsi berlebihan dapat meningkatkan kolesterol LDL dan risiko penyakit jantung serta stroke. Batasi lemak jenuh hingga maksimal 10% energi harian (sekitar 22 g pada 2.000 kkal).' if gagal_l else 'Memenuhi ambang numerik klaim lemak jenuh yang diuji.')
                st.markdown(f'<div class="risk"><strong>{"⚠️" if gagal_n else "✓"} Natrium:</strong> {pesan_n}<br><strong>{"⚠️" if gagal_l else "✓"} Lemak jenuh:</strong> {pesan_l}</div>',unsafe_allow_html=True)
            with st.expander('Lihat perhitungan'):
                st.write(f'Lemak jenuh: {l:g} / {t:g} × 100 = {pl:.6g} g per 100 g')
                st.write(f'Natrium: ({n:g} / 1000) / {t:g} × 100 = {pn:.6g} g per 100 g')
        st.caption('Penilaian ambang numerik penelitian; peringatan edukatif, bukan diagnosis atau penilaian keamanan pangan.')
    a,b=st.columns(2)
    a.button('← Kembali ke deteksi',on_click=pindah,args=(2,))
    b.button('Analisis foto baru',on_click=ulang)
