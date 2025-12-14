# app.py
# File ini berisi logika inti aplikasi Flask, termasuk definisi Blueprint,
# pemuatan model, fungsi preprocessing, dan endpoint API.

import logging
import uuid
from flask import Flask, request, jsonify, render_template, Blueprint
import joblib
import pandas as pd
import numpy as np

# ==============================================================================
# 0. KONFIGURASI LOGGING (Untuk monitoring dan debugging yang lebih baik)
# ==============================================================================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==============================================================================
# 1. KONFIGURASI APLIKASI DAN MODEL PATHS
# ==============================================================================
class Config:
    """Menyimpan semua konfigurasi penting secara terpusat.
    Ini termasuk path model, scaler, dan daftar fitur yang diharapkan.
    """
    # Path ke model dan scaler yang telah disimpan
    MODEL_PATH = 'lightgbm_model.pkl'  # Model terbaik yang diidentifikasi
    SCALER_PATH = 'standard_scaler.pkl'  # Scaler yang digunakan untuk fitur numerik

    # Daftar fitur mentah yang diharapkan dari input (payload JSON atau form HTML).
    # Ini mencakup semua kolom yang mungkin diberikan oleh pengguna.
    RAW_FEATURES = [
        'Date', 'Store ID', 'Product ID', 'Category', 'Region', 'Inventory Level',
        'Units Sold', 'Units Ordered', 'Price', 'Discount', 'Weather Condition',
        'Promotion', 'Competitor Pricing', 'Seasonality', 'Epidemic',
        'SUPPLIER', 'ITEM TYPE', 'RETAIL SALES', 'holiday_season', 'promotion_applied',
        'competitor_price_index', 'economic_index', 'weather_impact', 'price', # 'price' here refers to the one from df3, distinct from the 'Price' from df1
        'discount_percentage', 'sales_revenue',
        'demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28'
    ]

    # Daftar fitur yang diharapkan SETELAH SEMUA PROSES PREPROCESSING.
    # Ini HARUS sama persis dengan X_train.columns.tolist() dari notebook.
    # Urutan dan nama kolom sangat KRITIS untuk prediksi yang benar.
    EXPECTED_FEATURES_AFTER_PREPROCESSING = [
        'Inventory Level', 'Units Sold', 'Units Ordered', 'Price', 'Discount',
        'Promotion', 'Competitor Pricing', 'Epidemic', 'RETAIL SALES', 'holiday_season',
        'promotion_applied', 'competitor_price_index', 'economic_index', 'weather_impact',
        'price', 'discount_percentage', 'sales_revenue', 'region_Europe', 'region_North America',
        'store_type_Retail', 'store_type_Wholesale', 'category_Cabinets', 'category_Chairs',
        'category_Sofas', 'category_Tables', 'Units Sold_capped', 'Price_capped',
        'Inventory Level_capped', 'Units Ordered_capped', 'Competitor Pricing_capped',
        'RETAIL SALES_capped', 'price_capped', 'discount_percentage_capped', 'sales_revenue_capped',
        'year', 'month', 'day', 'dayofweek', 'dayofyear', 'weekofyear', 'quarter',
        'demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28',
        'Store ID_S001', 'Store ID_S002', 'Store ID_S003', 'Store ID_S004', 'Store ID_S005',
        'Product ID_P0001', 'Product ID_P0002', 'Product ID_P0003', 'Product ID_P0004',
        'Product ID_P0005', 'Product ID_P0006', 'Product ID_P0007', 'Product ID_P0008',
        'Product ID_P0009', 'Product ID_P0010', 'Product ID_P0011', 'Product ID_P0012',
        'Product ID_P0013', 'Product ID_P0014', 'Product ID_P0015', 'Product ID_P0016',
        'Product ID_P0017', 'Product ID_P0018', 'Product ID_P0019', 'Product ID_P0020',
        'Category_Clothing', 'Category_Electronics', 'Category_Furniture', 'Category_Groceries',
        'Category_Toys', 'Region_East', 'Region_North', 'Region_South', 'Region_West',
        'Weather Condition_Cloudy', 'Weather Condition_Rainy', 'Weather Condition_Snowy',
        'Weather Condition_Sunny', 'Seasonality_Autumn', 'Seasonality_Spring',
        'Seasonality_Summer', 'Seasonality_Winter', 'SUPPLIER_Unknown', 'ITEM TYPE_Unknown'
    ]
    
    # Daftar fitur numerik yang akan diskalakan oleh StandardScaler
    # Ini harus persis sama dengan `numerical_features_to_scale` di notebook Step 9.
    NUMERICAL_FEATURES_TO_SCALE = [
        'Inventory Level', 'Units Sold', 'Units Ordered', 'Price', 'Discount',
        'Promotion', 'Competitor Pricing', 'Epidemic', 'RETAIL SALES',
        'holiday_season', 'promotion_applied', 'competitor_price_index',
        'economic_index', 'weather_impact', 'price', 'discount_percentage',
        'sales_revenue'
    ]

    # Daftar fitur numerik yang akan dikenai capping
    # Ini harus persis sama dengan `numerical_features_for_capping` di notebook Step 4.
    NUMERICAL_FEATURES_FOR_CAPPING = [
        'Units Sold', 'Price', 'Inventory Level', 'Units Ordered', 'Competitor Pricing',
        'RETAIL SALES', 'price', 'discount_percentage', 'sales_revenue'
    ]


# ==============================================================================
# 2. INISIALISASI BLUEPRINT DAN PEMUATAN ASET ML (MODEL & SCALER)
# ==============================================================================
# Membuat Blueprint untuk mengorganisir rute-rute terkait prediksi.
# Ini memungkinkan kita memisahkan logika aplikasi dengan lebih baik.
prediction_app = Blueprint('prediction_app', __name__)

# Memuat model dan scaler sekali saja saat modul ini diimpor.
# Ini penting untuk efisiensi agar tidak memuat ulang setiap kali ada permintaan.
model_pipeline = None
scaler = None

try:
    model_pipeline = joblib.load(Config.MODEL_PATH)
    logging.info(f"✅ Model berhasil dimuat dari path: {Config.MODEL_PATH}")
except Exception as e:
    logging.error(f"❌ KRITIS: Gagal memuat model '{Config.MODEL_PATH}'. API tidak akan berfungsi. Error: {e}")

try:
    scaler = joblib.load(Config.SCALER_PATH)
    logging.info(f"✅ Scaler berhasil dimuat dari path: {Config.SCALER_PATH}")
except Exception as e:
    logging.error(f"❌ KRITIS: Gagal memuat scaler '{Config.SCALER_PATH}'. Preprocessing akan gagal. Error: {e}")

# ==============================================================================
# 3. FUNGSI LOGIKA PREPROCESSING
#    Fungsi ini adalah replika akurat dari langkah-langkah preprocessing di notebook.
# ==============================================================================
def preprocess_input(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Menerapkan semua langkah preprocessing pada DataFrame input agar sesuai
    dengan format data pelatihan model.
    """
    df = input_df.copy()

    # --- 3.1. Penanganan Input Mentah & Imputasi Default (Replikasi Notebook Step 1) ---
    # Memastikan semua kolom dari Config.RAW_FEATURES ada di df dengan nilai default
    # jika tidak disediakan dalam input payload. Ini menangani kasus di mana input
    # mungkin tidak lengkap (misalnya, jika beberapa kolom df2/df3 tidak selalu tersedia).
    for col in Config.RAW_FEATURES:
        if col not in df.columns or df[col].isnull().all(): # Cek jika kolom tidak ada atau semua valuenya NaN
            if col in ['SUPPLIER', 'ITEM TYPE']:
                df[col] = 'Unknown'
            elif col in ['RETAIL SALES', 'holiday_season', 'promotion_applied',
                         'competitor_price_index', 'economic_index', 'weather_impact',
                         'price', 'discount_percentage', 'sales_revenue']:
                df[col] = 0.0
            elif col in ['demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28']:
                # Fitur lag/rolling seharusnya disediakan oleh input atau dihitung dari DB historis.
                # Untuk deployment sederhana, kita asumsikan 0 jika tidak disediakan.
                df[col] = 0.0
            elif col in ['Epidemic', 'Promotion']:
                df[col] = 0 # Default ke 0 (false) jika tidak ada wabah/promosi yang ditentukan
            # Fitur lain seperti 'Inventory Level', 'Units Sold', 'Units Ordered', 'Price', 'Discount'
            # diasumsikan akan selalu disediakan oleh form/input yang wajib.

    # Konversi tipe data awal yang aman untuk kolom numerik dan datetime.
    # Parameter errors='coerce' akan mengubah nilai yang tidak bisa dikonversi menjadi NaN.
    for col in Config.NUMERICAL_FEATURES_TO_SCALE + Config.NUMERICAL_FEATURES_FOR_CAPPING + \
               ['demand_lag_7', 'demand_lag_28', 'demand_rolling_mean_7', 'demand_rolling_mean_28']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0) # Mengisi NaN yang dihasilkan dengan 0
    
    # Kolom 'Promotion' dan 'Epidemic' juga perlu dipastikan numerik (int/float)
    df['Promotion'] = pd.to_numeric(df['Promotion'], errors='coerce').fillna(0).astype(int)
    df['Epidemic'] = pd.to_numeric(df['Epidemic'], errors='coerce').fillna(0).astype(int)

    # --- 3.2. Rekayasa Fitur Berbasis Waktu (Replikasi Notebook Step 5) ---
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if df['Date'].isnull().any():
        raise ValueError("Format 'Date' tidak valid atau kosong di input.")
        
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['day'] = df['Date'].dt.day
    df['dayofweek'] = df['Date'].dt.dayofweek
    df['dayofyear'] = df['Date'].dt.dayofyear
    df['weekofyear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['Date'].dt.quarter

    # --- 3.3. Deteksi dan Perlakuan Outlier (Capping) (Replikasi Notebook Step 4) ---
    # Menerapkan capping pada fitur numerik tertentu yang rentan outlier.
    for col in Config.NUMERICAL_FEATURES_FOR_CAPPING:
        if col in df.columns:
            # Untuk inferensi, kita tidak bisa menghitung Q1/Q3/IQR dari satu baris input.
            # Nilai Q1, Q3, dan IQR HARUS DIambil dari data pelatihan asli.
            # Untuk saat ini, kita akan menggunakan Q1/Q3 dari training data (jika kita punya akses)
            # ATAU, untuk penyederhanaan deployment, kita akan membuat nilai capped baru yang nilainya sama dengan nilai original.
            # Praktik terbaik adalah memuat ambang batas capping (lower_bound, upper_bound) yang sudah dihitung dari training data.
            
            # Sebagai placeholder, kita akan membuat kolom _capped dengan nilai yang sama dengan kolom aslinya.
            # Dalam skenario produksi, Anda akan memuat nilai Q1 dan Q3 yang telah dihitung dari dataset pelatihan.
            df[f'{col}_capped'] = df[col] # Placeholder: tidak ada capping sebenarnya tanpa ambang batas yang dimuat
            logging.warning(f"Capping for '{col}' is a placeholder. In production, load pre-calculated Q1/Q3/IQR.")
        else:
            # Jika kolom asli tidak ada, tapi versi _capped diharapkan, inisialisasi dengan 0
            if f'{col}_capped' in Config.EXPECTED_FEATURES_AFTER_PREPROCESSING:
                df[f'{col}_capped'] = 0.0

    # --- 3.4. One-Hot Encoding (Replikasi Notebook Step 8) ---
    # Mengubah fitur kategorikal menjadi format numerik menggunakan One-Hot Encoding.
    # Penting untuk menyertakan semua kemungkinan kategori agar tidak ada mismatch kolom.
    categorical_cols_to_encode = ['Store ID', 'Product ID', 'Category', 'Region', 'Weather Condition', 'Seasonality', 'SUPPLIER', 'ITEM TYPE']
    df = pd.get_dummies(df, columns=categorical_cols_to_encode, dummy_na=False)

    # Menambahkan kolom boolean dari df3 yang diisi dengan False di notebook (Step 1).
    # Kolom-kolom ini mungkin tidak ada di input payload jika kondisinya False.
    boolean_cols_from_df3 = ['region_Europe', 'region_North America', 'store_type_Retail', 'store_type_Wholesale',
                             'category_Cabinets', 'category_Chairs', 'category_Sofas', 'category_Tables']
    for col in boolean_cols_from_df3:
        if col not in df.columns:
            df[col] = False # Default to False if not present in input

    # Hapus kolom tanggal asli karena sudah diekstraksi menjadi fitur berbasis waktu.
    df = df.drop('Date', axis=1)

    # --- 3.5. Penskalaan Fitur (Replikasi Notebook Step 9) ---
    # Menerapkan scaler yang telah dilatih pada fitur numerik yang relevan.
    if scaler is None:
        raise RuntimeError("Scaler belum dimuat. Tidak dapat melakukan penskalaan.")

    # Identifikasi kolom yang akan diskalakan yang benar-benar ada di DataFrame saat ini.
    cols_to_scale_present = [col for col in Config.NUMERICAL_FEATURES_TO_SCALE if col in df.columns]

    if cols_to_scale_present:
        # Scaler hanya boleh mentransformasi, BUKAN fit_transform saat inferensi.
        df[cols_to_scale_present] = scaler.transform(df[cols_to_scale_present])
    else:
        logging.warning("Tidak ada kolom numerik yang ditemukan untuk diskalakan.")

    # --- 3.6. Penyelarasan Kolom Akhir (Sangat Penting untuk Konsistensi Model) ---
    # Langkah ini memastikan DataFrame memiliki kolom yang sama persis dan dalam urutan yang sama
    # seperti DataFrame pelatihan model (X_train).

    # Dapatkan daftar kolom yang ada saat ini di DataFrame yang sedang diproses.
    current_cols = set(df.columns)
    # Dapatkan daftar kolom yang diharapkan oleh model (dari Config).
    expected_cols = set(Config.EXPECTED_FEATURES_AFTER_PREPROCESSING)

    # Tambahkan kolom yang hilang dan isi dengan 0.
    # Ini terutama untuk one-hot encoded features yang mungkin tidak muncul dalam satu input tertentu.
    missing_cols = list(expected_cols - current_cols)
    if missing_cols:
        df = df.reindex(columns=df.columns.tolist() + missing_cols, fill_value=0)
        logging.info(f"Ditambahkan kolom yang hilang: {missing_cols}")

    # Hapus kolom tambahan yang mungkin ada di input tetapi tidak diharapkan oleh model.
    extra_cols = list(current_cols - expected_cols)
    if extra_cols:
        df = df.drop(columns=extra_cols)
        logging.info(f"Dihapus kolom ekstra: {extra_cols}")
    
    # Pastikan urutan kolom sama persis seperti saat training.
    # Ini sangat penting karena model tidak menggunakan nama kolom, hanya posisi kolom.
    final_df = df[Config.EXPECTED_FEATURES_AFTER_PREPROCESSING]

    return final_df

def generate_business_recommendation(prediction_value: float) -> str:
    """Menghasilkan rekomendasi bisnis berdasarkan nilai prediksi permintaan."""
    if prediction_value >= 150:
        return "📈 **TINGKAT PERMINTAAN TINGGI:** Segera tingkatkan level inventaris dan pertimbangkan untuk meluncurkan kampanye *pre-order* untuk memaksimalkan potensi penjualan. Promosi lanjutan mungkin akan sangat efektif." # Diperkaya
    elif prediction_value >= 75:
        return "📊 **TINGKAT PERMINTAAN SEDANG:** Pertahankan level inventaris saat ini, namun pantau tren penjualan secara berkala. Pertimbangkan promosi minor atau *bundling* untuk mendorong sedikit peningkatan volume penjualan tanpa risiko berlebih." # Diperkaya
    else:
        return "📉 **TINGKAT PERMINTAAN RENDAH:** Kurangi pemesanan inventaris baru secara agresif. Fokus pada strategi pembersihan stok lama dengan penawaran diskon yang menarik, *bundling* produk, atau penempatan di lokasi strategis. Hindari penumpukan inventaris yang tidak perlu." # Diperkaya

# ==============================================================================
# 4. DEFINISI ENDPOINT/ROUTE API (Menangani permintaan HTTP)
# ==============================================================================
@prediction_app.route('/', methods=['GET'])
def home():
    """Menyajikan halaman frontend utama (dashboard.html)."""
    logging.info("Akses ke halaman utama (dashboard.html).")
    return render_template('dashboard.html', title='DemandForecaster Pro')

@prediction_app.route('/health', methods=['GET'])
def health_check():
    """Endpoint untuk memeriksa 'kesehatan' aplikasi dan status pemuatan aset ML."""
    status_message = {
        "status": "ok",
        "model_loaded": model_pipeline is not None,
        "scaler_loaded": scaler is not None,
        "message": "" 
    }
    if not status_message["model_loaded"]:
        status_message["message"] += "Model belum dimuat. "
    if not status_message["scaler_loaded"]:
        status_message["message"] += "Scaler belum dimuat. "
    if status_message["message"]:
        status_message["status"] = "degraded"
    
    logging.info(f"Health check status: {status_message['status']}")
    return jsonify(status_message), 200 if status_message["status"] == "ok" else 500

@prediction_app.route('/predict', methods=['POST'])
def predict():
    """Endpoint API utama untuk melakukan prediksi permintaan berdasarkan input JSON."""
    request_id = str(uuid.uuid4()) # ID unik untuk setiap permintaan, berguna untuk tracing log
    logging.info(f"== [REQUEST START: {request_id}] ==")
    
    # Memastikan model dan scaler telah dimuat sebelum mencoba prediksi
    if model_pipeline is None or scaler is None:
        error_msg = 'Model atau Scaler tidak tersedia. Silakan periksa log server.'
        logging.error(f"[REQUEST: {request_id}] ❌ Gagal prediksi: {error_msg}")
        return jsonify({'error': error_msg}), 500

    try:
        # Menerima input JSON dari permintaan POST
        json_data = request.get_json()
        if not json_data:
            error_msg = 'Input data JSON tidak boleh kosong.'
            logging.error(f"[REQUEST: {request_id}] ❌ Error input: {error_msg}")
            return jsonify({'error': error_msg}), 400
        
        logging.info(f"[REQUEST: {request_id}] 📥 Input mentah: {json_data}")
        
        # Mengubah data JSON menjadi DataFrame pandas untuk preprocessing
        # Pastikan input selalu dalam bentuk list of dicts agar DataFrame terbentuk dengan benar
        if not isinstance(json_data, list):
            json_data = [json_data]
        input_df = pd.DataFrame(json_data)
        
        # Memanggil fungsi preprocessing untuk menyiapkan data
        processed_df = preprocess_input(input_df)
        logging.info(f"[REQUEST: {request_id}] ✅ Data berhasil di-preprocess. Shape: {processed_df.shape}")
        
        # Melakukan prediksi menggunakan model yang sudah dimuat
        prediction = model_pipeline.predict(processed_df)
        prediction_value = prediction[0] # Ambil nilai prediksi pertama (jika hanya satu input)
        
        # Memastikan nilai prediksi tidak negatif
        prediction_value = max(0, round(float(prediction_value), 2))
        
        # Membuat rekomendasi bisnis berdasarkan prediksi
        recommendation = generate_business_recommendation(prediction_value)
        
        logging.info(f"[REQUEST: {request_id}] 📊 Prediksi berhasil: {prediction_value:.2f}")

        # Menyusun respons JSON yang kaya informasi untuk frontend
        response = {
            'request_id': request_id,
            'prediction': {
                'value': prediction_value,
                'unit': 'units'
            },
            'recommendation': recommendation,
            # Opsional: Mengirim kembali input yang telah diproses untuk debugging/verifikasi
            'processed_input_head': processed_df.head(1).to_dict(orient='records')
        }
        
        logging.info(f"== [REQUEST END: {request_id}] ==")
        return jsonify(response), 200

    except ValueError as ve:
        # Menangkap error spesifik terkait validasi data atau format
        logging.error(f"[REQUEST: {request_id}] ❌ Error validasi input: {ve}", exc_info=True)
        return jsonify({'error': f'Data input tidak valid: {ve}'}), 400
    except KeyError as ke:
        # Menangkap error jika ada kolom yang diharapkan hilang setelah preprocessing
        logging.error(f"[REQUEST: {request_id}] ❌ Error kolom hilang: {ke}. Pastikan semua fitur yang dibutuhkan ada.", exc_info=True)
        return jsonify({'error': f'Kolom yang dibutuhkan hilang: {ke}. Periksa input Anda.'}), 400
    except Exception as e:
        # Menangkap error internal lainnya yang tidak terduga
        logging.error(f"[REQUEST: {request_id}] ❌ Error internal tidak terduga: {e}", exc_info=True)
        return jsonify({'error': 'Terjadi kesalahan internal pada server. Silakan coba lagi.'}), 500

# ==============================================================================
# 5. APPLICATION FACTORY (Fungsi untuk membuat instance aplikasi Flask)
# ==============================================================================
def create_app():
    """
    Factory function untuk membuat dan mengkonfigurasi instance aplikasi Flask.
    Digunakan oleh `run.py`.
    """
    app = Flask(__name__, instance_relative_config=True)
    
    # Mendaftarkan blueprint kita ke aplikasi utama
    app.register_blueprint(prediction_app)
    
    return app