# Panduan Anotasi Manual (Sebelum Anotasi Dimulai)

**Aturan Utama:** Anotator **dilarang** melihat nilai MAR, blendshape, atau keluaran model selama proses pelabelan. Anotasi dilakukan murni secara visual dari pemutar video dengan mencatat `start_s` dan `end_s` (detik).

## Definisi 3 Kelas
| Label | Nama | Definisi Operasional |
| :---: | :--- | :--- |
| **0** | **Normal** | Mulut tertutup atau ekspresi netral tanpa aktivitas bicara maupun menguap (termasuk diam, menoleh, atau mengedip). |
| **1** | **Talking** | Gerakan bibir/rahang berulang dengan durasi buka mulut singkat/bervariasi saat berbicara atau bernyanyi. |
| **2** | **Yawning** | Pembukaan rahang lebar yang terjadi bertahap, bertahan pada puncak bukaan, lalu menutup kembali (umumnya $\ge 1.0\text{–}1.5$ detik) tanpa pola artikulasi bicara. |

## Format File CSV (`annotator_A.csv` & `annotator_B.csv`)
Kolom wajib: `video,start_s,end_s,label` (opsional `duration_s` untuk referensi).
```csv
video,start_s,end_s,label
Female/1-FemaleNoGlasses-Yawning.avi,10.5,14.2,2
nitymed_talking_clip.mp4,3.0,9.5,1
```
- **Data berlabel ganda:** Pilih **20–30% video** secara acak/stratified untuk dianotasi oleh kedua anotator (`annotator_A.csv` & `annotator_B.csv`) secara independen.
- **Batas ambigu:** Margin `±0.5 s` di sekitar batas `start_s`/`end_s` otomatis diabaikan oleh notebook `v3` (`ignore_margin_s = 0.5`).
