import re
from pathlib import Path
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# app.py berada di folder utama proyek, sejajar dengan folder models/ dan templates/
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "naive_bayes_sms_spam.pkl"

model = None
model_error = None

try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    model_error = str(exc)


# Fungsi membersihkan teks
stopwords_indonesia = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu",
    "untuk", "dengan", "pada", "adalah", "atau", "akan",
    "ada", "saya", "aku", "kami", "kita", "kamu", "anda",
    "dia", "mereka", "nya", "ya", "tidak", "bukan",
    "dalam", "karena", "jika", "bila", "agar", "sudah",
    "belum", "telah", "bisa", "dapat", "jadi", "lebih",
    "juga", "saja", "sangat", "oleh", "sebagai", "saat",
    "sampai", "buat", "apa", "siapa", "bagaimana",
    "kapan", "dimana", "mana", "kan", "lah", "pun"
}


def preprocess_text(teks):
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)
    teks = re.sub(r"[^a-zA-Z0-9\s]", " ", teks)
    teks = re.sub(r"\b\d+\b", " ", teks)

    tokens = teks.split()

    tokens = [
        kata for kata in tokens
        if kata not in stopwords_indonesia and len(kata) > 1
    ]

    return " ".join(tokens)


@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    pesan = ""
    probabilitas_ham = None
    probabilitas_spam = None

    if request.method == "POST":
        pesan = request.form.get("pesan", "").strip()

        if not pesan:
            hasil = "Silakan masukkan pesan SMS terlebih dahulu."
        elif model is None:
            hasil = f"Model gagal dimuat: {model_error}"
        else:
            teks_bersih = preprocess_text(pesan)

            if not teks_bersih:
                hasil = "Pesan tidak memiliki kata yang dapat dianalisis."
            else:
                try:
                    prediksi = model.predict([teks_bersih])[0]
                    probabilities = model.predict_proba([teks_bersih])[0]

                    probabilitas_ham = round(float(probabilities[0]) * 100, 2)
                    probabilitas_spam = round(float(probabilities[1]) * 100, 2)

                    if prediksi == 1:
                        hasil = "SPAM"
                    else:
                        hasil = "HAM"
                except Exception as exc:
                    hasil = f"Terjadi kesalahan saat memproses prediksi: {exc}"

    return render_template(
        "index.html",
        hasil=hasil,
        pesan=pesan,
        probabilitas_ham=probabilitas_ham,
        probabilitas_spam=probabilitas_spam
    )


if __name__ == "__main__":
    app.run(debug=True)
