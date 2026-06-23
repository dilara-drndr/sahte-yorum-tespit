from flask import Flask, request, jsonify, render_template
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

# Modelleri ve vectorizer'ı yükle
with open("svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)

with open("nb_model.pkl", "rb") as f:
    nb_model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def metin_temizle(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/tahmin', methods=['POST'])
def tahmin():
    data = request.get_json()
    yorum = data.get('yorum', '')

    if not yorum.strip():
        return jsonify({'hata': 'Yorum boş olamaz.'}), 400

    temiz = metin_temizle(yorum)
    vektor = vectorizer.transform([temiz])

    # SVM tahmini
    svm_sonuc = svm_model.predict(vektor)[0]
    svm_skor = svm_model.decision_function(vektor)[0]
    # Skoru 0-1 arasına normalize et (sigmoid benzeri)
    import math
    svm_guven = round(1 / (1 + math.exp(-svm_skor)) * 100, 1)

    # Naive Bayes tahmini
    nb_sonuc = nb_model.predict(vektor)[0]
    nb_prob = nb_model.predict_proba(vektor)[0]
    nb_guven = round(max(nb_prob) * 100, 1)

    etiket_map = {1: 'SAHTE', 0: 'GERÇEK', 'Y': 'SAHTE', 'N': 'GERÇEK'}

    return jsonify({
        'svm': {
            'etiket': etiket_map.get(svm_sonuc, str(svm_sonuc)),
            'guven': svm_guven,
            'sahte': svm_sonuc in [1, 'Y']
        },
        'nb': {
            'etiket': etiket_map.get(nb_sonuc, str(nb_sonuc)),
            'guven': nb_guven,
            'sahte': nb_sonuc in [1, 'Y']
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
