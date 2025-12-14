//* ==============================================================================
 //* script.js - Otak Frontend untuk DemandForecaster Pro
 //* ==============================================================================
 //* File ini mengelola seluruh interaktivitas dashboard:
 //* 1. Mendengarkan event submit pada form.
 //* 2. Memvalidasi dan mengumpulkan data input dari pengguna.
 //* 3. Mengirim data ke API backend Flask secara asinkron (tanpa reload halaman).
 //* 4. Mengelola state UI (menampilkan loader, hasil, atau pesan error).
// * 5. Menampilkan hasil prediksi dan rekomendasi dengan animasi yang menarik.
 //* ==============================================================================
 //*/

document.addEventListener('DOMContentLoaded', () => {

    // --- [1] DOM ELEMENT CACHING ---
    // Mengambil semua elemen HTML yang akan dimanipulasi agar lebih efisien.
    const predictionForm = document.getElementById('prediction-form');
    const submitButton = document.getElementById('submit-btn');
    
    // UI State Containers
    const instructionMessage = document.getElementById('instruction-message');
    const loaderWrapper = document.getElementById('loader-wrapper');
    const resultContent = document.getElementById('result-content');
    const errorMessage = document.getElementById('error-message');
    
    // Result Display Spans/Paragraphs
    const demandPredictionSpan = document.getElementById('demand-prediction');
    const recommendationTextP = document.getElementById('business-recommendation');
    const errorTextP = document.getElementById('error-text');

    // ==========================================================================
    // 2. FUNGSI UTILITY & UI MANAGEMENT
    // ==========================================================================
    
    /**
     * Mengatur elemen mana yang harus tampil atau disembunyikan berdasarkan state aplikasi.
     * @param {'initial' | 'loading' | 'success' | 'error'} state - Kondisi UI saat ini.
     * @param {object} [data] - Data yang akan ditampilkan (untuk state 'success' atau 'error').
     */
    const updateUIState = (state, data = {}) => {
        // Reset semua state container terlebih dahulu
        instructionMessage.classList.add('hidden');
        loaderWrapper.classList.add('hidden');
        resultContent.classList.add('hidden');
        errorMessage.classList.add('hidden');

        // Reset dan aktifkan kembali tombol submit
        submitButton.disabled = false;
        submitButton.textContent = 'Dapatkan Prediksi & Rekomendasi';

        switch (state) {
            case 'loading':
                loaderWrapper.classList.remove('hidden');
                submitButton.disabled = true; // Nonaktifkan tombol saat loading
                submitButton.textContent = 'Menganalisis...';
                break;
            case 'success':
                resultContent.classList.remove('hidden');
                animateValue(demandPredictionSpan, 0, data.prediction.value, 1200); // Durasi animasi 1.2 detik
                recommendationTextP.innerHTML = data.recommendation; // innerHTML untuk merender tag <strong>, 📈, dll.
                break;
            case 'error':
                errorMessage.classList.remove('hidden');
                errorTextP.textContent = data.message;
                break;
            default: // 'initial' state
                instructionMessage.classList.remove('hidden');
                break;
        }
    };
    
    /**
     * Efek animasi "counting up" untuk nilai numerik.
     * @param {HTMLElement} element - Elemen span tempat angka akan ditampilkan.
     * @param {number} start - Angka awal (biasanya 0).
     * @param {number} end - Angka tujuan (hasil prediksi).
     * @param {number} duration - Durasi animasi dalam milidetik.
     */
    function animateValue(element, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            const currentValue = start + progress * (end - start);
            element.textContent = Math.floor(currentValue).toLocaleString('id-ID');
            if (progress < 1) {
                window.requestAnimationFrame(step);
            } else {
                element.textContent = Math.floor(end).toLocaleString('id-ID'); // Pastikan nilai akhir tepat
            }
        };
        window.requestAnimationFrame(step);
    }

    // ==========================================================================
    // 3. EVENT LISTENER UTAMA - SAAT FORM DI-SUBMIT
    // ==========================================================================
    predictionForm.addEventListener('submit', async (event) => {
        event.preventDefault(); // Mencegah form me-reload halaman
        updateUIState('loading');

        // --- Mengumpulkan Data Form menjadi Objek JSON ---
        const formData = new FormData(predictionForm);
        const inputData = {};
        let isValid = true; // Flag untuk validasi

        // Iterasi melalui semua input form
        for (const [key, value] of formData.entries()) {
            const inputElement = document.querySelector(`[name="${key}"]`);
            
            // Validasi dasar untuk input kosong (jika ada atribut 'required')
            if (inputElement && inputElement.required && !value) {
                isValid = false;
                // Tampilan feedback error bisa ditambahkan di sini (misal: border merah)
                console.error(`Field required '${key}' is empty.`);
                break;
            }

            // Konversi nilai numerik dan boolean
            if (inputElement && (inputElement.type === 'number' || inputElement.type === 'range')) {
                inputData[key] = parseFloat(value); // Konversi ke float
            } else if (inputElement && inputElement.type === 'checkbox') {
                inputData[key] = inputElement.checked ? 1 : 0; // Konversi checkbox ke 1 atau 0
            } else if (inputElement && inputElement.tagName === 'SELECT' && (key === 'Epidemic' || key === 'Promotion' || key === 'holiday_season' || key === 'promotion_applied' || key === 'weather_impact')) {
                inputData[key] = parseInt(value); // Konversi select boolean ke integer 0 atau 1
            } else {
                inputData[key] = value;
            }
        }

        if (!isValid) {
            updateUIState('error', { message: 'Harap isi semua field yang wajib diisi.' });
            return;
        }

        // Log ke konsol browser untuk debugging
        console.log('Data yang akan dikirim ke API:', JSON.stringify(inputData, null, 2));

        // --- Mengirim Permintaan Asinkron ke API Backend ---
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(inputData),
            });
            
            const result = await response.json();

            if (response.ok) { // Status code 200-299
                console.log('Respons Sukses dari API:', result);
                updateUIState('success', result);
            } else { // Status code 4xx atau 5xx
                console.error('Respons Error dari API:', result);
                const errorMessageText = result.error || 'Terjadi kesalahan tidak dikenal dari server.';
                updateUIState('error', { message: errorMessageText });
            }

        } catch (networkError) { // Error jaringan atau server tidak berjalan
            console.error('Network/Fetch Error:', networkError);
            const errorMessageText = `Gagal terhubung ke API. Pastikan server (python app.py) sudah berjalan. Detail Teknis: ${networkError.message}`;
            updateUIState('error', { message: errorMessageText });
        }
    });

    // --- Inisialisasi State Awal ---
    updateUIState('initial');
});