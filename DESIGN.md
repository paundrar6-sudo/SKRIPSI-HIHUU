---
version: 2
name: laporan-moneter
description: "Dashboard riset dengan gaya laporan kebijakan moneter. Dua warna utama: navy #0E2A47 (pita judul, data IHSG, tombol utama) dan kertas #F6F4EF (latar halaman). Aksen emas #C98A1A dipakai hemat untuk penanda: garis bawah pita judul, tab aktif, angka kunci di pita, seri BI-Rate, dan prediksi LSTM. Judul memakai Source Serif 4, isi IBM Plex Sans. Grafik dan tabel ada di panel putih bergaris tipis, tanpa bayangan."

colors:
  navy: "#0E2A47"          # warna utama 1
  paper: "#F6F4EF"         # warna utama 2 (latar)
  gold: "#C98A1A"          # aksen
  white: "#FFFFFF"         # panel grafik, tabel, metrik
  ink: "#14233A"           # teks isi (14,4:1 di atas kertas)
  ink-muted: "#4F5B6B"     # teks sekunder dan catatan (6,3:1)
  ink-subtle: "#8A94A3"    # seri kontrol (Fed), garis nol; bukan untuk teks
  hairline: "#DCD5C6"      # garis panel dan pemisah
  surface: "#EDE8DD"       # kepala tabel, latar sekunder widget
  grid: "#E6E0D3"          # garis kisi grafik
  on-navy-muted: "#C9D3DF" # teks sekunder di pita navy (9,6:1)
  steel: "#4A7BA6"         # seri kurs USD/IDR
  naik: "#1F7A4D"          # semantik: naik / positif
  turun: "#B3261E"         # semantik: turun / negatif

typography:
  display: { fontFamily: Source Serif 4, fontSize: 1.9rem, fontWeight: 600, lineHeight: 1.25 }
  angka-besar: { fontFamily: Source Serif 4, fontSize: 3.5rem, fontWeight: 600, lineHeight: 1.05, numerals: tabular lining }
  heading: { fontFamily: Source Serif 4, fontWeight: 600, letterSpacing: -0.01em }
  body: { fontFamily: IBM Plex Sans, fontSize: 16px, fontWeight: 400, lineHeight: 1.5, letterSpacing: 0.16px }
  catatan: { fontFamily: IBM Plex Sans, fontSize: 14px, fontWeight: 400, lineHeight: 1.55, maxWidth: 85ch }
  label: { fontFamily: IBM Plex Sans, fontSize: 14px, fontWeight: 400, color: ink-muted }

rounded:
  default: 2px

spacing:
  base: 4px
  panel-padding: 8px
  pita-judul: 28px 32px 24px 32px
---

## Gagasan

Tampilan mengambil rasa **laporan kebijakan moneter dan papan kurs**: kertas hangat, tinta navy, dan
emas sebagai penanda. Navy dan emas juga dekat dengan warna rupiah dan publikasi bank sentral, yang
sesuai dengan topik BI-Rate dan kurs. Dashboard tetap berupa alat kerja: tab, tabel, formulir, dan
grafik memakai komponen Streamlit standar. Gaya hanya menyumbang warna, huruf, kerapatan, dan satu ciri.

**Ciri khas:** pita judul navy di bagian atas dengan garis bawah emas 3px. Angka kunci di pita
(tanggal data terakhir, jumlah hari bursa) ditulis tebal berwarna emas. Garis penanda tab aktif juga emas.

## Aturan warna

- **Dua warna utama**:
  - navy untuk pita judul, judul bagian, tombol utama, garis IHSG, dan nilai metrik;
  - kertas untuk latar halaman.
- **Aksen emas** hanya untuk:
  - garis bawah pita;
  - tab aktif;
  - angka kunci di pita;
  - seri BI-Rate dan prediksi LSTM di grafik;
  - cincin fokus dan seleksi teks.

  Jangan pakai emas untuk latar panel atau teks isi di atas kertas, karena kontrasnya kurang.
- **Satu warna per variabel di semua grafik:**

  | Variabel | Warna |
  |---|---|
  | IHSG | navy |
  | BI-Rate | emas |
  | Kurs USD/IDR | steel |
  | Fed Funds | abu-abu `ink-subtle` |
  | Prediksi/model | emas (konstanta `BLUE` di `app.py` kini berisi emas, demi kompatibilitas) |

- **Hijau `naik` dan merah `turun` hanya untuk arti naik/turun**, bukan hiasan. Di peta korelasi,
  skala warnanya merah → putih → navy.
- Kontras teks minimal 4,5:1. Semua pasangan di atas sudah diperiksa.

## Huruf

- Judul (h1–h3, pita judul, judul grafik) memakai **Source Serif 4** tebal 600, karena terasa seperti
  laporan. Isi, tabel, dan label memakai **IBM Plex Sans** 400 dengan tracking 0,16px.
- Angka di metrik dan pita memakai `font-variant-numeric: tabular-nums` agar kolomnya sejajar.
- Jangan ada eyebrow, yaitu label kecil di atas judul. Konteksnya ditaruh di baris meta di bawah judul.

## Permukaan

- Grafik Plotly, tabel, metrik, dan kotak ber-border ditaruh di **panel putih** dengan garis 1px `hairline`.
  Tidak ada bayangan, gradasi, atau efek kaca.
- Sudut panel 2px. Jangan pakai pill, dan jangan pakai garis tebal di satu sisi kotak.
- Plotly memakai `layout_dasar()`:
  - latar putih;
  - kisi `grid`;
  - judul serif navy;
  - tooltip navy bertepi emas.

## Komponen

- **Tab**: label `ink-muted`. Tab aktif berwarna navy, tebal 600, dengan penanda emas 3px.
- **Tombol utama**: latar navy, teks kertas. Saat hover, tepinya berubah emas.
- **Metrik** (`st.metric`): panel putih bergaris dengan nilai navy.
- **Catatan** (`p.catatan`): 14px `ink-muted`, lebar maksimal 85ch.

## Berkas terkait

- `.streamlit/config.toml`: tema dasar Streamlit (warna, font, radius, warna kategori grafik).
- `app.py`, bagian "Warna": konstanta Python dan CSS tambahan.
- Grafik PNG untuk Word (`figures.py`) **sengaja tidak ikut** gaya ini, agar gambar di naskah tidak berubah.
