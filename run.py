# run.py
# File ini berfungsi sebagai titik masuk (entry point) untuk menjalankan aplikasi.
# Praktik ini memisahkan antara pembuatan aplikasi dan menjalankannya.

from app import create_app

# Membuat instance aplikasi menggunakan factory function
app = create_app()

if __name__ == '__main__':
    # Menjalankan aplikasi dengan mode debug aktif.
    # host='0.0.0.0' membuat server dapat diakses dari luar (misalnya dari Docker atau jaringan lokal).
    # port=5000 adalah port default Flask.
    # debug=True akan mengaktifkan debug mode, yang berguna untuk pengembangan (auto-reload, debugger).
    # Pastikan untuk menonaktifkan debug=True di lingkungan produksi untuk keamanan dan performa.
    app.run(host='0.0.0.0', port=5000, debug=True)