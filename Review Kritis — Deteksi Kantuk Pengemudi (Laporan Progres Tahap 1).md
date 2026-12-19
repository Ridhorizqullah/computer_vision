# Review Kritis — Deteksi Kantuk Pengemudi (Laporan Progres Tahap 1)

Nov 17, 2026 · @kasloo

## A. Executive summary

**Putusan: revisi mayor sebelum masuk implementasi.** Referensinya nyata (15/15 DOI cocok di Crossref), tetapi laporan ini memuat tiga arsitektur yang berbeda, label kelas yang mencampur "mata tertutup" dengan "mengantuk", dan klaim novelty yang sudah dikerjakan oleh dua paper di daftar Anda sendiri.

Tiga temuan yang paling menentukan:

1. **Arsitektur tidak konsisten (fundamental).** Judul menyebut "CNN–Transformer/GRU", bagian Arsitektur menjelaskan CNN–Transformer per citra mata tanpa model temporal, sedangkan bagian Kebaharuan menjelaskan MobileNetV2 + EAR/MAR + GRU dual-branch. Pembaca tidak tahu sistem mana yang akan dibangun.
2. **Novelty sudah ada di literatur Anda.** Bouyer et al. (2026, paper No. 1) sudah memakai MediaPipe → EAR/MAR → model temporal pada YawDD dan NTHU-DDD. Mahapatra et al. (2026, paper No. 7) sudah memakai CNN + GRU + EAR. Gap "belum ada yang menggabungkan" tidak bisa dipertahankan.
3. **Dataset tidak mendukung desain.** MRL Eye berupa potongan citra mata inframerah tanpa urutan waktu (tidak bisa melatih GRU), YawDD tidak berlabel menurut penyedianya, dan label uji NTHU-DDD tidak dirilis publik. "Gabungan tiga dataset + cross-subject 70/15/15" belum bisa dijalankan seperti tertulis.

Kabar baiknya, ketiga masalah ini bisa diperbaiki tanpa mengganti topik. Arah yang realistis ada di bagian J: MRL Eye untuk melatih klasifikasi status mata, NTHU-DDD sebagai data utama temporal dengan pembagian per subjek, YawDD hanya untuk validasi MAR, dan novelty dibingkai ulang sebagai studi ablasi yang terukur.

### Skor reviewer (0–100)

| Aspek | Skor | Alasan singkat |
| --- | --- | --- |
| Kualitas literature review | 50 | Metadata valid, tetapi berupa tabel ringkasan tanpa sintesis; 4 dari 15 paper tidak berbasis kamera. |
| Relevansi referensi | 60 | 9 paper relevan langsung; sumber fundamental (EAR, PERCLOS, MediaPipe, GRU, dataset) tidak ada. |
| Kekuatan research gap | 35 | Gap 1 dibantah paper No. 1 dan No. 7; judul Gap 2 tidak sesuai isinya. |
| Kekuatan novelty | 30 | Kombinasi komponen yang sudah ada, belum ada hipotesis yang bisa diuji. |
| Konsistensi metodologi | 30 | Tiga arsitektur, label kelas tercampur, ambang batas tanpa dasar. |
| Kesesuaian dataset | 40 | Dataset tepat secara topik, tetapi format, label, dan domain tidak cocok dengan pipeline. |
| Kelayakan implementasi | 65 | Komponen ringan dan tersedia; layak bila cakupan dipersempit. |
| **Kualitas keseluruhan** | **45** | Fondasi topik baik; desain penelitian belum siap dieksekusi. |

Catatan cara membaca: fakta yang saya verifikasi diberi sumber di Lampiran. Kalimat yang diawali "Menurut reviewer" adalah interpretasi saya, bukan fakta dari paper.

## B. Audit kelengkapan dokumen

Dua dari 12 bagian yang diminta tidak ada sama sekali (rumusan masalah/tujuan dan rencana evaluasi), dan empat bagian saling bertentangan. Tingkat: **F** = fundamental, **M** = mayor, **m** = minor.

| Bagian | Yang sudah benar | Masalah | Tingkat | Contoh perbaikan |
| --- | --- | --- | --- | --- |
| 1. Judul | Menyebut real-time, EAR/MAR, spatio-temporal ringan. | "CNN–Transformer/GRU" ambigu: Transformer atau GRU? Bagian Kebaharuan tidak memakai Transformer sama sekali. | M | "Deteksi Kantuk Pengemudi Real-Time dengan Fusi Fitur Geometris Wajah dan Fitur Visual MobileNetV2 pada Model Temporal GRU" |
| 2. Latar belakang | Alur intrusif → non-intrusif → tantangan visi sudah logis. | Klaim "penyebab utama kecelakaan fatal" tanpa sitasi atau angka. Tidak ada sitasi sama sekali di bagian ini. | M | Tambahkan data kecelakaan (WHO/NHTSA/Korlantas) dan 2–3 sitasi untuk tiap tantangan. |
| 3. Rumusan masalah & tujuan | — | Tidak ada. | F | Tulis 3 pertanyaan penelitian yang bisa diuji (contoh di bagian J). |
| 4. Input/output | Input dan output disebut eksplisit. | Output "Open/Awake vs Closed/Drowsy" mencampur **status mata** dengan **status kantuk**. Mata tertutup saat berkedip bukan kantuk. | F | Pisahkan: (a) status mata per frame Open/Closed, (b) status pengemudi per jendela waktu Alert/Drowsy. |
| 5. Dataset | Tiga dataset publik yang dikenal, tautan dicantumkan. | Tidak menyebut format, label, fps, resolusi, atau peran tiap dataset. Ada tanda koma liar dan dua heading kosong setelah tabel. | M | Tambah kolom: modalitas, label, fps, subjek, peran dalam penelitian (bagian E). |
| 6. Arsitektur | Ada tiga tahap yang jelas. | Bertentangan dengan Kebaharuan (lihat A.1). GRU tidak muncul di arsitektur. Gambar 1 berupa bentuk tanpa alt text. | F | Satu arsitektur saja (diagram di bagian F). |
| 7. Literature review | 15 paper, metadata DOI lengkap dan valid. | Kumpulan ringkasan, bukan sintesis. Tidak ada kriteria seleksi atau string pencarian. | M | Kelompokkan per tema dan tambahkan protokol pencarian (bagian J). |
| 8. Analisis kritis | Tiga paper terdekat dipilih dengan alasan. | Paper 1 salah dibaca: "CNN" di Bouyer adalah konvolusi 1D atas deret fitur, bukan CNN citra. | M | Koreksi deskripsi (bagian C). |
| 9. Research gap | Mencoba menurunkan gap dari literatur. | Gap 1 dibantah paper No. 1 dan No. 7. Judul Gap 2 (fusi fitur) tidak cocok dengan isinya (evaluasi lintas subjek). | F | Lihat bagian G. |
| 10. Novelty | Komponen dinyatakan eksplisit. | Hanya penggabungan; klaim "menjamin ketahanan" berlebihan. | M | Ubah menjadi hipotesis ablasi yang terukur. |
| 11. Metodologi | Split per subjek sudah disebut. | Tidak ada desain eksperimen, baseline, ablasi, atau uji statistik. | F | Lihat bagian H. |
| 12. Rencana implementasi & evaluasi | Rencana mingguan konkret. | Hanya satu minggu ke depan; metrik hanya Akurasi, F1, FPS. | M | Rencana 6–8 minggu + metrik tiga tingkat (bagian H). |

## C. Audit 15 literatur

**Semua 15 DOI valid**: judul, penulis pertama, jurnal, volume, dan tahun cocok dengan Crossref. Tidak ada referensi palsu. Namun isi hanya bisa saya verifikasi penuh untuk paper No. 1 (Springer, akses terbuka) dan abstrak paper No. 3. Halaman ScienceDirect tidak bisa diakses dari sini, sehingga angka hasil di 13 paper Elsevier lainnya **belum terverifikasi**. Cocokkan sendiri dengan PDF-nya sebelum dikutip.

### Verifikasi dan relevansi per paper

| No | Paper | Metadata | Isi | Relevansi | Catatan reviewer |
| --- | --- | --- | --- | --- | --- |
| 1 | [Bouyer et al. 2026](https://doi.org/10.1007/s44163-026-01575-8), Discover AI 6, art. 809 | ✓ | ✓ penuh | Sangat tinggi | **Salah baca di laporan.** "CNN" di paper ini adalah konvolusi 1D atas deret 9 fitur landmark (EAR kiri/kanan, MAR, lebar/tinggi mata dan mulut), bukan CNN citra. Dataset: YawDD (349 video, split acak terstratifikasi 70/30, tidak dinyatakan per subjek) dan NTHU-DDD. Tidak ada FPS atau latensi terukur, jadi "real-time" di tabel Anda adalah klaim penulis, bukan hasil. Angka FNR 0,045 tidak konsisten dengan recall 96,5%. |
| 2 | [Paul et al. 2026](https://doi.org/10.1016/J.PROCS.2026.06.353), Procedia CS 283 | ✓ (8 penulis) | Belum | Tinggi | Macro F1 91,2% lebih tinggi dari akurasi 89,9%: tidak mustahil, tetapi jarang. Cek ulang di PDF. Nama dataset tidak disebut di tabel. |
| 3 | [Li et al. 2026](https://doi.org/10.1016/J.ESWA.2026.132423), ESWA 323 | ✓ | Abstrak ✓ | Tinggi | Abstrak mengonfirmasi tiga masalah (variasi wajah, beda setup kamera, label tidak konsisten) dan komponen augmentasi landmark + gradient reversal. Angka 2,7–5,3% dan nama tiga dataset belum terverifikasi. |
| 4 | [El-Nabi et al. 2025](https://doi.org/10.1016/J.ENGAPPAI.2025.112665), EAAI 162 | ✓ | Belum | Tinggi | Pakai MRL Eye. Tanyakan: bagaimana EAR dihitung pada potongan citra mata MRL yang tidak berisi wajah utuh? |
| 5 | [Venkateswarlu & Chirra 2025](https://doi.org/10.1016/J.ARRAY.2025.100425), Array 27 | ✓ | Belum | Sedang | Akurasi 99,76% pada citra statis 4 kelas: kemungkinan split acak per gambar (bocor identitas). Sebutkan nama datasetnya. |
| 6 | [Caiza et al. 2026](https://doi.org/10.1016/J.PROCS.2026.08.422), Procedia CS 290 | ✓ | Belum | Tinggi | Satu-satunya paper dengan perangkat edge (Jetson) dan PERCLOS. Rujukan baik untuk metrik real-time. |
| 7 | [Mahapatra et al. 2026](https://doi.org/10.1016/J.ARRAY.2025.100631), Array 29 | ✓ | Belum | Sangat tinggi | **Paling dekat dengan usulan Anda** (CNN + GRU + EAR, Raspberry Pi). Tabel tidak menyebut angka hasil. Wajib dijadikan pembanding utama. |
| 8 | [Mora et al. 2026](https://doi.org/10.1016/J.BSPC.2026.109793), BSPC 119 | ✓ | Belum | Tidak langsung | Sensor kursi, telemetri, EEG/ECG/EMG. Bukan visi. Hanya berguna untuk argumen "prediksi" vs "deteksi". |
| 9 | [Chew et al. 2024](https://doi.org/10.32604/CMC.2024.056367), CMC 81(3) | ✓ | Belum | Sedang | Wajah + detak jantung dari kamera. Relevan untuk bagian multimodal saja. |
| 10 | [Rajput et al. 2025](https://doi.org/10.1016/J.PROCS.2025.04.079), Procedia CS 259 | ✓ | Belum | Tinggi | Dukungan langsung untuk MobileNetV2 pada status mata. Dataset tidak disebut. |
| 11 | [You et al. 2027](https://doi.org/10.1016/J.BSPC.2026.111692), BSPC 131 | ✓ (terbit cetak Maret 2027) | Belum | Tidak langsung | EEG. Tahun 2027 benar menurut Crossref, bukan salah ketik. |
| 12 | [Ye et al. 2026](https://doi.org/10.1016/J.JOBE.2026.116103), J. Building Eng. 124 | ✓ | Belum | Tidak langsung (topik), tinggi (metodologi) | Pekerja kantor, bukan pengemudi. Tetapi angka subject-independent (akurasi 68,0%) adalah bukti penting bahwa evaluasi lintas subjek menurunkan performa. |
| 13 | [Kanigoro & Asdyo 2024](https://doi.org/10.1016/j.procs.2024.10.281), Procedia CS 245 | ✓ | Belum | Rendah–sedang | WIDER FACE adalah dataset deteksi wajah, bukan kantuk. mAP@0,5 sekitar 0,3 tergolong lemah. |
| 14 | [Asdyo, Kanigoro & Rojali 2023](https://doi.org/10.1016/j.procs.2023.10.551), Procedia CS 227 | ✓ | Belum | Sedang | Landmark + LightGBM. Baseline non-deep learning yang berguna. |
| 15 | [Peker, Peker & Zengin 2026](https://doi.org/10.1016/J.MEASUREMENT.2026.121676), Measurement 279 | ✓ | Belum | Tinggi | Review terbaru. Pakai sebagai kerangka taksonomi metode dan protokol evaluasi. |

### Evaluasi kualitas literature review

- **Relevansi.** 9 paper relevan langsung (No. 1–7, 10, 15). 4 paper tidak berbasis kamera atau bukan pengemudi (No. 8, 11, 12, dan sebagian 9). Menurut reviewer, No. 8 dan 11 bisa diganti.
- **Komposisi waktu.** 1 paper 2023, 2 paper 2024, 4 paper 2025, 8 paper 2026–2027. Tidak ada satu pun sumber fundamental. Metode inti Anda (EAR, PERCLOS, MediaPipe, MobileNetV2, GRU) dan ketiga dataset tidak dikutip dari sumber aslinya.
- **Ringkasan vs sintesis.** Tabel hanya mendaftar per paper. Belum ada perbandingan lintas paper.
- **Kontradiksi yang belum dibahas.** Paper dengan citra statis dan split yang tidak jelas melaporkan 97–99,8% (No. 4, 5, 10). Paper dengan evaluasi video atau lintas subjek jauh lebih rendah: 89,9% (No. 2) dan 68,0% (No. 12). Menurut reviewer, selisih ini kemungkinan besar dijelaskan oleh protokol evaluasi, bukan arsitektur. Ini justru argumen terkuat untuk penelitian Anda dan belum ditulis.
- **Paper penting yang belum masuk.** Lihat bagian J.4.

## D. Matriks kecocokan literatur dengan metode

Empat dari sembilan metode punya dukungan yang cukup. Dua yang paling lemah justru inti klaim Anda: penggabungan tiga dataset dan ambang batas temporal.

| Metode yang diusulkan | Literatur pendukung (dari 15) | Bukti dari penelitian | Tingkat kesesuaian | Kekurangan |
| --- | --- | --- | --- | --- |
| MediaPipe Face Mesh | No. 1 | No. 1 memakai 468 landmark Face Mesh untuk EAR, MAR, dan dimensi mata/mulut (terverifikasi). | Sesuai sebagian | Sumber asli Face Mesh (Kartynnik et al., 2019) tidak dikutip. Paper itu dirancang untuk efek AR pada kamera RGB, bukan untuk citra inframerah malam seperti NTHU-DDD. |
| EAR | No. 1, 4, 7, 14 | No. 1 memakai EAR sebagai fitur (terverifikasi). No. 4 menyebut ambang 0,2 (belum terverifikasi). | Sangat sesuai | Soukupóvá & Čech (2016), sumber asli EAR, tidak dikutip. EAR bervariasi per orang, sehingga ambang tetap perlu kalibrasi. |
| MAR | No. 1, 5 | No. 1 memakai MAR (terverifikasi). No. 5 memakai kelas yawn/no\_yawn. | Sesuai sebagian | Menguap adalah tanda kantuk yang lemah dan sering terlambat. Tidak ada paper yang menunjukkan MAR menambah akurasi di atas EAR. |
| PERCLOS dan durasi penutupan mata | No. 6 | No. 6 memakai metrik PERCLOS di Jetson (belum terverifikasi). | Sesuai sebagian | Definisi standar PERCLOS (mata tertutup ≥80% dalam jendela 1 menit; Wierwille 1994, Dinges 1998) tidak dikutip. Ambang 0,8 detik tidak punya sumber. |
| MobileNetV2 | No. 10 | No. 10 memakai MobileNetV2 + transfer learning untuk status mata (belum terverifikasi). | Sesuai sebagian | Hanya satu paper. Tidak ada perbandingan dengan backbone ringan lain (EfficientNet-B0, MobileNetV3, CNN kecil). Sumber asli Sandler et al. (2018) tidak dikutip. |
| GRU | No. 7 | No. 7 memakai CNN + GRU. No. 1 melaporkan baseline GRU 91,43% di bawah model mereka 97,5% (terverifikasi). | Sesuai sebagian | Bukti dari No. 1 justru menunjukkan GRU kalah dari CNN-1D + Transformer pada data yang sama. Tidak ada argumen GRU vs LSTM vs TCN. |
| Hybrid/dual-branch (visual + geometris) | No. 5 (CNN + ViT paralel, beda konsep) | Tidak ada paper di daftar yang menguji fusi fitur CNN citra dengan EAR/MAR lalu melakukan ablasi. | Kurang didukung | Ini bisa menjadi celah yang sah, **tetapi hanya jika dibuktikan dengan ablasi**: visual saja vs geometris saja vs gabungan. |
| Cross-subject validation | No. 3, 12, 15 | No. 12 melaporkan F1 0,718 dan akurasi 68,0% lintas subjek. No. 15 menekankan pengaruh protokol evaluasi. | Sangat sesuai | Belum dijelaskan bagaimana subjek dipisah ketika tiga dataset dengan ID subjek berbeda digabung. |
| Gabungan MRL Eye + NTHU-DDD + YawDD | No. 4 (MRL), No. 1 (YawDD, NTHU) | Tidak ada paper di daftar yang menggabungkan ketiganya. No. 3 justru menunjukkan pergeseran domain antar dataset menurunkan performa. | Tidak memiliki dukungan memadai | Format, modalitas, dan label berbeda (bagian E). |

### Jawaban delapan pertanyaan

1. **Apakah MobileNetV2 punya dasar kuat?** Cukup untuk klasifikasi status mata (No. 10), tetapi belum kuat sebagai pilihan terbaik. Fakta: MobileNetV2 dirancang untuk perangkat bergerak. Menurut reviewer, Anda perlu membandingkan minimal dengan satu CNN kecil yang dilatih dari nol, karena citra mata MRL berukuran kecil dan grayscale.
2. **GRU vs LSTM vs Transformer?** Chung et al. (2014) menemukan GRU sebanding dengan LSTM. Bouyer et al. (No. 1) melaporkan baseline GRU 91,43% vs LSTM 92,38% vs model Transformer mereka 97,5% pada YawDD. Jadi GRU tidak lebih akurat; alasan yang sah hanyalah parameter lebih sedikit (3 gerbang vs 4) dan data latih yang sedikit. Klaim "jauh lebih ringan dari LSTM" di tabel Kendala berlebihan: selisihnya sekitar seperempat parameter pada ukuran hidden yang sama. Uji ketiganya dalam ablasi.
3. **Apakah EAR dan MAR relevan?** EAR: ya, didukung kuat (Soukupóvá & Čech 2016; No. 1). MAR: relevan untuk menguap, tetapi menguap adalah tanda sekunder. Jangan jadikan MAR penentu alarm.
4. **Apakah PERCLOS indikator temporal yang valid?** Ya, PERCLOS adalah ukuran kantuk dari kamera yang paling banyak divalidasi (Dinges et al. 1998). Syaratnya: definisi P80 dan jendela waktu (umumnya 1 menit) harus diikuti. EAR tidak langsung mengukur "persentase kelopak tertutup", jadi Anda perlu memetakan EAR ke tingkat penutupan per subjek.
5. **Apakah fusi fitur CNN + geometris benar-benar berkontribusi?** Belum ada bukti di literatur Anda. Ini hipotesis, bukan fakta. Buktikan dengan ablasi tiga kondisi pada split lintas subjek yang sama.
6. **Apakah gabungan tiga dataset memungkinkan?** Tidak sebagai satu set latih tunggal. Bisa jika tiap dataset diberi peran berbeda (bagian E).
7. **Apakah arsitektur menjawab gap?** Belum. Gap 1 (efisiensi + temporal) dijawab sebagian, tetapi gap itu sendiri lemah. Gap 2 (generalisasi lintas kondisi) tidak dijawab oleh arsitektur; yang menjawabnya adalah protokol evaluasi.
8. **Metode yang kurang dukungan?** Ambang 0,8 detik, penggabungan tiga dataset, ROI 224×224 dari citra mata kecil, dan fusi dual-branch.

## E. Audit dataset dan kompatibilitasnya

**Ketiga dataset tidak bisa digabung menjadi satu set latih.** Masing-masing hanya cocok untuk satu tahap pipeline, dan pembagian 70/15/15 perlu diganti.

| Dataset | Isi (terverifikasi) | Label | Cocok untuk | Tidak cocok untuk |
| --- | --- | --- | --- | --- |
| [MRL Eye](https://mrl.cs.vsb.cz/eyedataset.html) | 84.898 citra mata **inframerah**, 37 orang (33 pria, 4 wanita), resolusi rendah dan tinggi, beberapa sensor. | Per citra: ID subjek, gender, kacamata, status mata, refleksi, pencahayaan, sensor. | Melatih dan menguji klasifikasi status mata Open/Closed, dengan split per ID subjek. | GRU: tidak ada urutan waktu. EAR/MAR: tidak ada wajah utuh untuk landmark. Label kantuk: tidak ada. |
| NTHU-DDD | Video 640×480 dari 36 subjek, 5 skenario (tanpa kacamata, kacamata, kacamata hitam, malam tanpa kacamata, malam berkacamata). 30 fps, kecuali skenario malam 15 fps. Diakuisisi dengan iluminasi inframerah aktif. | Per frame: kantuk (drowsy/non-drowsy), mata, kepala, mulut. Set latih 18 subjek dan evaluasi 4 subjek; label set uji tidak tersedia publik. | Data utama untuk model temporal (EAR/MAR + fitur visual → GRU) dan evaluasi lintas subjek. | Klaim kondisi nyata: kantuknya **diperankan** oleh relawan, bukan kantuk fisiologis. |
| [YawDD](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset) | Mobil sungguhan. Set kamera spion: 322 video (normal, bicara/bernyanyi, menguap; 3–4 video per subjek). Set kamera dasbor: 29 video. | **Tidak berlabel** menurut penyedia; label hanya pada level nama video. Tidak ada label kantuk. | Validasi MAR dan deteksi menguap, setelah Anda membuat anotasi frame menguap sendiri. | Klasifikasi kantuk; pelatihan GRU kantuk. Bicara dan bernyanyi juga membuka mulut, sehingga MAR rawan alarm palsu. |

### Jawaban pertanyaan audit

- **MRL untuk temporal?** Tidak. MRL hanya untuk classifier status mata.
- **NTHU-DDD untuk kantuk?** Ya, ada label kantuk per frame. Gunakan set latih 18 subjek + evaluasi 4 subjek (22 subjek berlabel), bukan 36.
- **YawDD cukup untuk MAR?** Cukup untuk menguji MAR, tetapi Anda harus membuat label frame menguap sendiri. Dokumentasikan protokol anotasinya.
- **Masalah domain.** MRL = potongan mata IR grayscale. NTHU-DDD = wajah penuh, IR, 15/30 fps. YawDD = RGB, mobil nyata, siang. Classifier mata yang dilatih di MRL perlu diuji ulang pada potongan mata dari NTHU-DDD sebelum dipakai di pipeline.
- **Resolusi dan fps.** Normalisasi semua video ke fps yang sama (mis. sampling ulang ke 15 fps) agar "durasi dalam frame" sama artinya. Simpan jendela dalam satuan detik, bukan jumlah frame.
- **Mencegah kebocoran data.** Pisahkan per subjek **di dalam setiap dataset**, karena ID subjek antar-dataset tidak bisa dicocokkan. Normalisasi fitur (mean/std) dihitung dari set latih saja. Jendela geser tidak boleh melintasi batas subjek atau video.

### Apakah 70/15/15 tepat?

Tidak untuk NTHU-DDD. Dengan 22 subjek berlabel, 15% berarti sekitar 3 subjek untuk validasi dan 3 untuk uji. Satu subjek yang mudah atau sulit akan menggeser hasil besar-besaran. Alternatif yang lebih valid:

1. **Leave-one-subject-out** atau **GroupKFold 5-fold berdasarkan subjek** pada 18 subjek latih, dan laporkan rata-rata ± simpangan baku.
2. **4 subjek evaluasi resmi** NTHU-DDD sebagai set uji akhir yang tidak pernah disentuh saat tuning, agar hasil Anda bisa dibandingkan dengan paper lain.
3. MRL Eye: GroupKFold per ID subjek (37 subjek), untuk classifier mata saja.

## F. Audit arsitektur sistem

**Alur di prompt reviewer (Video → … → CNN + Geometris → GRU → … → Alert) belum tertulis di laporan.** Bagian Arsitektur laporan mengklasifikasi satu citra mata per frame dengan CNN–Transformer, lalu memakai aturan durasi. Tidak ada GRU dan tidak ada jalur EAR/MAR ke model. Diagram di bawah adalah versi yang menurut reviewer konsisten dengan klaim novelty Anda.

&#91;embedded content: arsitektur yang direkomendasikan · 2 cabang, 1 model temporal\]

Setiap dataset mendapat satu peran: MRL Eye melatih classifier mata, NTHU-DDD melatih dan menguji GRU, YawDD hanya memvalidasi MAR.

| Titik periksa | Temuan | Rekomendasi |
| --- | --- | --- |
| ROI mata 224×224 | Citra MRL berukuran kecil; memperbesar ke 224×224 hanya menambah komputasi, tidak menambah informasi. Dua mata × 224² per frame juga membebani CPU. | Pakai 64×64 atau 96×96 grayscale. MobileNetV2 tetap bisa dipakai dengan input kecil (atau ganti CNN kecil). Uji ukuran sebagai ablasi. |
| Bentuk input CNN dan GRU | Tidak dijelaskan. Laporan tidak menyebut panjang sekuens, dimensi fitur, atau stride. | CNN: (B·T, 1, 64, 64) → embedding 128-d per frame. GRU: (B, T, 128 + k) dengan T = jendela 2–4 detik, k = jumlah fitur geometris. Tulis eksplisit. |
| Fusi EAR/MAR dengan fitur visual | Tidak dijelaskan. | Concatenate per frame setelah normalisasi z-score per subjek (dari frame awal yang diasumsikan sadar) atau per set latih. Uji juga fusi akhir (dua GRU, gabung di logit). |
| GRU menerima sekuens atau satu gambar? | Di laporan, model hanya menerima satu gambar. | GRU harus menerima sekuens fitur per frame. Label = kantuk pada akhir jendela (dari label NTHU-DDD). |
| Frame tanpa wajah | Tidak ditangani. | Tambahkan fitur biner `face_found`; isi nilai hilang dengan nilai terakhir hingga N frame; lebih dari N frame berturut-turut → status "tidak bisa dinilai" dan dicatat terpisah, bukan dianggap mata tertutup. |
| Ambang 0,8 detik | Tidak ada sumber. Literatur memakai definisi operasional mikrotidur yang berbeda-beda (mulai ≈0,5 detik). | Pilih ambang berdasarkan data: sapu 0,4–2,0 detik pada set validasi dan pilih titik yang memaksimalkan F1 atau sesuai batas alarm palsu. Laporkan sebagai hiperparameter, bukan fakta. |
| Ambang PERCLOS | Tidak didefinisikan ("level kritis"). | Pakai P80 dalam jendela 60 detik sebagai definisi; tentukan ambang dari data validasi. Catatan: klip NTHU-DDD bisa lebih pendek dari 60 detik, jadi jendela mungkin perlu dipendekkan dan hal itu harus dinyatakan. |
| Klaim real-time | Belum dapat dibuktikan; Colab/Kaggle bukan perangkat target. | Ukur FPS dan latensi end-to-end pada CPU laptop biasa (dan Raspberry Pi bila tersedia), dengan resolusi dan batch 1 seperti pemakaian nyata. |
| Kompleksitas | Dual-branch + MediaPipe + GRU realistis untuk CPU bila input mata kecil. Versi CNN–Transformer per frame lebih berat. | Buang cabang Transformer dari judul dan arsitektur, atau jadikan pembanding saja. |

## G. Audit research gap dan novelty

**Gap seperti tertulis tidak lolos.** Gap 1 dibantah literatur Anda sendiri, dan Gap 2 punya judul tentang fusi tetapi isinya tentang protokol evaluasi. Gap yang **bisa dipertahankan** ada, tetapi bentuknya pertanyaan empiris, bukan "belum ada yang menggabungkan".

| Research gap | Bukti literatur | Solusi yang diusulkan | Cara membuktikan | Status |
| --- | --- | --- | --- | --- |
| Gap 1 (laporan): model ringan hanya klasifikasi per frame tanpa temporal | Dibantah: No. 1 memodelkan deret EAR/MAR dengan konvolusi 1D + Transformer; No. 7 memakai CNN + GRU + EAR di Raspberry Pi. | MobileNetV2 + GRU | — | **Tidak valid** |
| Gap 2 (laporan): kurang fusi fitur geometris + visual lintas kondisi | Isi paragraf membahas evaluasi lintas subjek (No. 3, 15), bukan fusi. | Dual-branch + cross-subject | — | **Tidak konsisten** |
| G1 usulan: kontribusi fitur visual CNN di atas fitur geometris belum pernah diuji dengan ablasi lintas subjek | No. 1 memakai fitur geometris saja; No. 4, 5, 10 memakai citra saja; tidak ada di daftar yang membandingkan keduanya pada split yang sama (perlu dicek ulang di PDF No. 7). | Dual-branch dengan ablasi | F1 lintas subjek: geometris saja vs visual saja vs gabungan, 5-fold per subjek + uji statistik berpasangan | **Layak, bisa diuji** |
| G2 usulan: akurasi tinggi di literatur kemungkinan bergantung pada split acak | No. 4, 5, 10 (97–99,8%) vs No. 2 (89,9%) dan No. 12 (68,0% subject-independent). | Laporkan model yang sama dengan split acak vs split per subjek | Selisih F1 antar dua protokol pada data dan model yang sama | **Layak, kontribusi metodologis** |
| G3 usulan: klaim real-time jarang diukur di perangkat tanpa GPU | No. 1 tidak mengukur FPS atau latensi (terverifikasi). No. 6 mengukur di Jetson. | Pipeline ringan di CPU | FPS, latensi p50/p95, parameter, ukuran model di CPU laptop | **Layak** |

### Penilaian novelty

Menurut reviewer, novelty sebagai "arsitektur baru" tidak cukup kuat, karena seluruh komponennya sudah ada di No. 1 dan No. 7. Untuk proyek mata kuliah atau skripsi S1, novelty yang **jujur dan bisa diuji** lebih bernilai: (1) studi ablasi kontribusi fitur visual vs geometris di bawah evaluasi lintas subjek, dan (2) pengukuran dampak protokol split terhadap angka yang dilaporkan. Keduanya realistis dengan komputasi Colab.

Hapus kata "menjamin ketahanan" dari paragraf Kebaharuan. Ganti dengan hipotesis, misalnya: "Kami menguji apakah penambahan fitur visual MobileNetV2 meningkatkan F1 lintas subjek dibandingkan fitur geometris saja, khususnya pada skenario malam dan berkacamata."

## H. Audit metodologi dan metrik evaluasi

**Rencana saat ini hanya menyebut Akurasi, F1, dan FPS. Itu tidak cukup untuk tiga klaim Anda** (klasifikasi, deteksi dini temporal, dan real-time). Setiap klaim butuh metrik di tingkatnya sendiri.

| Tingkat | Metrik wajib | Metrik opsional | Catatan |
| --- | --- | --- | --- |
| Klasifikasi status mata (MRL, per citra) | Precision, recall, F1 per kelas; confusion matrix | ROC-AUC | Akurasi saja menyesatkan bila kelas tidak seimbang. |
| Klasifikasi kantuk (NTHU-DDD, per jendela) | Macro-F1, recall kelas Drowsy, confusion matrix, ROC-AUC — semuanya mean ± SD antar-fold subjek | PR-AUC, balanced accuracy | Recall Drowsy diutamakan: kantuk yang terlewat lebih berbahaya daripada alarm palsu. |
| Deteksi temporal / alarm (per video) | Alarm palsu per jam mengemudi, latensi deteksi (detik dari awal episode kantuk sampai alarm), recall per episode | Korelasi PERCLOS dengan label | Bouyer et al. melaporkan FPR per jendela; per jam lebih bermakna bagi pengguna. |
| Real-time | FPS end-to-end, latensi per frame p50 dan p95, di CPU target | Penggunaan memori, konsumsi daya | Termasuk MediaPipe, bukan hanya model. |
| Efisiensi model | Jumlah parameter, ukuran file model (MB), FLOPs | Waktu latih | Bandingkan dengan baseline yang sama. |
| Counting / detection accuracy | Tidak relevan | — | Bukan tugas penghitungan objek. |

### Desain eksperimen minimal

1. **Baseline:** (a) aturan EAR + ambang, (b) MobileNetV2 per frame + aturan durasi, (c) fitur geometris + GRU.
2. **Usulan:** dual-branch + GRU.
3. **Ablasi:** tanpa cabang visual; tanpa MAR; GRU vs LSTM vs TCN; ukuran ROI 64 vs 96 vs 224.
4. **Protokol:** 5-fold per subjek pada 18 subjek latih NTHU-DDD; 4 subjek evaluasi resmi sebagai uji akhir; seed tetap, minimal 3 kali ulang.
5. **Analisis per kondisi:** hasil terpisah untuk skenario malam, berkacamata, dan kacamata hitam, karena klaim ketahanan Anda ada di sana.
6. **Uji statistik:** Wilcoxon signed-rank atas F1 per fold untuk usulan vs baseline terbaik.

Klaim real-time **hanya** bisa dibuktikan dengan pengukuran FPS dan latensi di perangkat tanpa GPU dengan batch 1. Angka dari Colab GPU tidak boleh dipakai sebagai bukti real-time.

## I. Sepuluh masalah paling kritis

Empat masalah CRITICAL harus diselesaikan sebelum menulis kode; tanpa itu hasil eksperimen tidak bisa ditafsirkan.

| # | Tingkat | Lokasi | Masalah | Dampak | Solusi konkret |
| --- | --- | --- | --- | --- | --- |
| 1 | CRITICAL | Judul, Arsitektur, Kebaharuan | Tiga arsitektur berbeda (CNN–Transformer per frame; CNN–Transformer/GRU; MobileNetV2 + EAR/MAR + GRU). | Tidak jelas apa yang diimplementasi dan diuji. | Tetapkan satu arsitektur (diagram bagian F), samakan judul dan Gambar 1. |
| 2 | CRITICAL | Input/Output, Tahap 2 | Kelas "Open/Awake vs Closed/Drowsy" menyamakan mata tertutup dengan kantuk. | Setiap kedipan menjadi "kantuk"; label NTHU-DDD tidak bisa dipakai dengan benar. | Dua tingkat output: status mata per frame dan status kantuk per jendela. |
| 3 | CRITICAL | Kandidat Dataset, Kebaharuan | Gabungan MRL + NTHU-DDD + YawDD sebagai satu set latih. MRL tanpa sekuens, YawDD tanpa label. | GRU tidak bisa dilatih dari MRL; label campur aduk; kebocoran domain. | Satu peran per dataset (bagian E). |
| 4 | CRITICAL | Research Gap | Gap 1 dibantah paper No. 1 dan No. 7 di daftar sendiri. | Reviewer atau penguji akan menolak klaim novelty. | Ganti dengan G1–G3 (bagian G). |
| 5 | MAJOR | Rencana Kerja | Split 70/15/15 pada 22 subjek berlabel NTHU-DDD → sekitar 3 subjek uji. | Varians hasil sangat tinggi. | GroupKFold per subjek + 4 subjek evaluasi resmi sebagai uji akhir. |
| 6 | MAJOR | Analisis Kritis Paper 1 | "CNN" di Bouyer et al. disalahartikan sebagai CNN citra; klaim real-time disalin tanpa bukti FPS. | Analisis kritis tidak akurat dan bisa dipersoalkan. | Koreksi deskripsi sesuai bagian C. |
| 7 | MAJOR | Output, Tahap 3 | Ambang 0,8 detik dan "PERCLOS level kritis" tanpa dasar. | Alarm tidak bisa dipertanggungjawabkan. | Tentukan ambang dari data validasi; pakai definisi P80. |
| 8 | MAJOR | Seluruh dokumen | Tidak ada rumusan masalah, tujuan, atau desain eksperimen (baseline, ablasi, statistik). | Tidak ada kriteria keberhasilan. | Tulis 3 RQ dan desain eksperimen bagian H. |
| 9 | MAJOR | Tabel Literatur | Tidak ada sumber fundamental (EAR, PERCLOS, MediaPipe, MobileNetV2, GRU, ketiga dataset); 4 paper non-visi. | Metode tidak berakar; literatur tampak dipilih karena tahun, bukan relevansi. | Tambah 8–10 sumber dasar (bagian J.4); ganti No. 8 dan 11. |
| 10 | MINOR | Format | Koma liar dan heading kosong setelah tabel dataset; Gambar 1 tanpa alt text; "putusputus"; tabel tanpa baris header berulang; klaim "menjamin". | Kesan kurang rapi; aksesibilitas rendah. | Lihat Lampiran. |

## J. Rekomendasi revisi

Urutan pengerjaan: J.1–J.3 dulu (mengubah teks saja), lalu J.5–J.7 sebelum menulis kode.

### J.1 Judul

"Deteksi Kantuk Pengemudi Real-Time Berbasis Fusi Fitur Geometris Wajah dan Fitur Visual Ringan dengan Pemodelan Temporal GRU: Evaluasi Lintas Subjek"

### J.2 Rumusan masalah (contoh)

1. Apakah penambahan fitur visual MobileNetV2 meningkatkan macro-F1 deteksi kantuk lintas subjek dibandingkan fitur geometris (EAR, MAR) saja?
2. Seberapa besar selisih performa model yang sama antara split acak per frame dan split per subjek?
3. Apakah pipeline usulan mencapai minimal 15 FPS end-to-end di CPU tanpa GPU?

### J.3 Research gap dan novelty

Ganti dua gap lama dengan G1–G3 di bagian G. Contoh paragraf:

> Penelitian terdahulu sudah memodelkan fitur geometris secara temporal (Bouyer et al., 2026) dan menggabungkan CNN dengan GRU (Mahapatra et al., 2026). Namun, kontribusi fitur visual di atas fitur geometris belum diuji melalui ablasi dengan protokol lintas subjek, padahal akurasi pada evaluasi lintas subjek dilaporkan jauh lebih rendah (Ye et al., 2026). Penelitian ini mengisi celah tersebut.

### J.4 Literatur tambahan

Yang sudah saya buka sumbernya:

- [Soukupóvá & Čech (2016)](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf), sumber asli EAR.
- [Dinges et al. (1998), NHTSA DOT HS 808 762](https://rosap.ntl.bts.gov/view/dot/2518/dot_2518_DS1.pdf), validasi PERCLOS.
- [Kartynnik et al. (2019)](https://arxiv.org/abs/1907.06724), MediaPipe Face Mesh (468 titik).
- [Chung et al. (2014)](https://arxiv.org/abs/1412.3555), perbandingan GRU vs LSTM.
- [Makalah ISVC 2018 dari MRL (nama penulis cek di PDF)](https://mrl.cs.vsb.cz/publications/ISVC18_for_reviews.pdf), sumber MRL Eye.
- [Abtahi et al., YawDD](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset), sitasi dataset dari penyedianya.
- [Lyu et al. (2018), LMDF](https://arxiv.org/abs/1801.02325), benchmark NTHU-DDD (akurasi 90,05% pada set evaluasi).
- [Albadawi et al. (2022), Sensors](https://doi.org/10.3390/s22052069), review sistem deteksi kantuk.
- [Wolter et al., "Blinking Beyond EAR"](https://arxiv.org/abs/2511.19519), kritik kestabilan EAR terhadap sudut kamera.

Dari pengetahuan reviewer (belum saya buka di sini, cek dulu sebelum dikutip): Sandler et al. (2018) MobileNetV2, CVPR; Weng et al. (2016) makalah dataset NTHU-DDD, ACCV Workshops; Ghoddoosian et al. (2019) UTA-RLDD, CVPR Workshops, dataset kantuk yang lebih realistis.

### J.5 Arsitektur

Pakai diagram bagian F. Jadikan CNN–Transformer hanya sebagai pembanding opsional, bukan bagian inti.

### J.6 Dataset dan pembagian

- MRL Eye → classifier mata, GroupKFold per 37 subjek.
- NTHU-DDD → GRU; 5-fold per subjek pada 18 subjek latih; 4 subjek evaluasi resmi sebagai uji akhir.
- YawDD → anotasi frame menguap sendiri (±30 video cukup), hanya untuk validasi MAR.

### J.7 Eksperimen dan metrik

Ikuti tabel dan desain di bagian H. Rencana kerja minggu depan cukup diubah menjadi: (1) unduh data dan petakan ID subjek; (2) skrip Face Mesh + EAR/MAR + `face_found` pada NTHU-DDD; (3) baseline aturan EAR + baseline geometris-GRU dengan split per subjek.

## K. Kesimpulan reviewer

**Literature review Anda belum mendukung metode yang diusulkan, tetapi bisa diperbaiki dalam satu iterasi.** Referensinya nyata dan topiknya tepat. Masalahnya ada pada cara referensi itu dipakai: dua paper yang paling relevan (No. 1 dan No. 7) justru membantah klaim novelty, dan dataset yang dipilih tidak cocok dengan pipeline yang ditulis.

Research gap dan novelty saat ini **tidak bisa dipertanggungjawabkan**. Versi yang bisa dipertanggungjawabkan adalah studi ablasi fusi fitur visual + geometris di bawah evaluasi lintas subjek, ditambah pengukuran real-time di CPU.

Sebelum masuk implementasi, wajib selesai: masalah #1–#4 di bagian I, rumusan masalah (J.2), dan protokol split per subjek (J.6). Setelah itu, rencana ini layak dikerjakan dalam waktu dan komputasi mahasiswa.

## Lampiran 1. Aksesibilitas dokumen (WCAG 2.1 AA, diterapkan pada .docx)

Tidak ada masalah kritis. Satu masalah mayor: kedua gambar tidak punya teks alternatif. Kontras warna tidak diperiksa karena isi .docx dibaca sebagai struktur, bukan dirender.

| # | Temuan | Kriteria | Tingkat | Perbaikan |
| --- | --- | --- | --- | --- |
| 1 | 2 objek gambar (termasuk Gambar 1) tanpa alt text. Pembaca layar hanya mengumumkan "gambar". | 1.1.1 Konten non-teks | Mayor | Word: klik kanan → Edit Alt Text → jelaskan alur tiga tahap. Di LaTeX/Overleaf: paket `pdfcomment` atau `\pdftooltip`, atau keterangan gambar yang deskriptif. |
| 2 | Satu Heading 1 dan dua Heading 2 kosong (setelah tabel dataset dan sebelum Analisis Kritis). | 1.3.1 Info dan relasi | Minor | Hapus heading kosong; pakai page break bila perlu jarak. |
| 3 | Judul dokumen ditulis sebagai paragraf biasa berindentasi kutipan, bukan style Title/Heading. | 1.3.1 | Minor | Pakai style Title, atau `\title{}` di LaTeX. |
| 4 | Keenam tabel tidak menandai baris header berulang. | 1.3.1 | Minor | Word: Table Properties → Row → "Repeat as header row". LaTeX: `longtable` dengan `\endhead`. |
| 5 | Tabel literatur 7 kolom memecah kata di tengah ("D rowsiness", "Ar tificial"). | Keterbacaan | Minor | Halaman lanskap, atau pecah menjadi dua tabel (metadata dan isi). |
| 6 | Bahasa dokumen tidak diset. | 3.1.1 Bahasa halaman | Minor | Set ke Indonesia. LaTeX: `\usepackage[bahasa]{babel}`. |

## Lampiran 2. Sumber verifikasi

Diperiksa pada 17 November 2026.

- Metadata ke-15 DOI: Crossref REST API (`api.crossref.org/works/<DOI>`).
- [Bouyer et al. 2026, teks lengkap (Springer)](https://link.springer.com/article/10.1007/s44163-026-01575-8)
- [Abstrak Li et al. 2026 (DrowsyDG-Video)](https://www.bohrium.com/scholar/A799NO08/Jiyao_Wang)
- [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html)
- [YawDD di IEEE DataPort](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset)
- [NTHU-DDD: spesifikasi video (640×480, 15/30 fps)](https://www.cnblogs.com/ocean1100/p/9210272.html)
- [NTHU-DDD: pembagian 18/4 subjek, set uji tidak tersedia](https://arxiv.org/pdf/2209.05269)
- [Lyu et al. 2018, benchmark NTHU-DDD](https://arxiv.org/pdf/1801.02325)
- [Definisi PERCLOS (FMCSA tech brief)](https://trid.trb.org/view/498744)
- [Dinges et al. 1998](https://rosap.ntl.bts.gov/view/dot/2518/dot_2518_DS1.pdf)
- [Definisi operasional mikrotidur 0,5–15 detik](https://pmc.ncbi.nlm.nih.gov/articles/PMC6869765)
- [Soukupóvá & Čech 2016](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- [Kartynnik et al. 2019](https://arxiv.org/pdf/1907.06724.pdf)
- [Chung et al. 2014](https://arxiv.org/abs/1412.3555)
- [CNN–GRU + EAR (Int. J. Neutrosophic Science, 2023), contoh kombinasi serupa di luar daftar Anda](https://psau.sa.elsevierpure.com/en/publications/utilizing-neutrosophic-logic-in-a-hybrid-cnn-gru-framework-for-dr)
