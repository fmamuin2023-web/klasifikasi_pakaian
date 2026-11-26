# Gunakan python slim image agar ukuran kontainer ringan
FROM python:3.10-slim

# Atur direktori kerja
WORKDIR /app

# Salin berkas konfigurasi
COPY requirements.txt .

# Install dependency tanpa cache agar hemat memori
RUN pip install --no-cache-dir -r requirements.txt

# Salin kode aplikasi dan bobot model PyTorch
COPY app.py .
COPY model_pakaian_best.pt .

# Ekspos port default
EXPOSE 8080

# Jalankan aplikasi
CMD ["python", "app.py"]