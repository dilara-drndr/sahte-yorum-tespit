import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
# 1. Veriyi oku 
dosya_yolu = r"C:\Users\dell\Desktop\yapay_zeka\new_data_train.csv"
df = pd.read_csv(dosya_yolu, sep='\t', on_bad_lines='skip')

# 2. Sadece ihtiyacımız olan sütunları seçelim
df = df[['reviewContent', 'flagged']]

# 3. Boş veri (NaN) kontrolü yapalım ve silelim
df.dropna(inplace=True)

print(df.head())
nltk.download('stopwords')
stop_words = set(stopwords.words('english')) # Veri seti Yelp olduğu için İngilizce [cite: 44]

def metin_temizle(text):
    # Küçük harfe çevir 
    text = text.lower()
    # Noktalama işaretlerini ve sayıları kaldır 
    text = re.sub(r'[^a-z\s]', '', text)
    # Stop-words (etkisiz kelimeler) çıkar 
    words = text.split()
    words = [w for w in words if w not in stop_words]
    
    return " ".join(words)

# Fonksiyonu tüm yorumlara uygula
df['temiz_yorum'] = df['reviewContent'].apply(metin_temizle)

from sklearn.feature_extraction.text import TfidfVectorizer

# 1. TF-IDF modelini oluşturalım
#en önemli 5000 kelimeyi alalım
vectorizer = TfidfVectorizer(max_features=5000)

# 2. Temizlenmiş metinleri sayısal bir matrise dönüştürelim 'temiz_yorum' sütununu
X = vectorizer.fit_transform(df['temiz_yorum'])

# 3. Hedef değişkenimizi (sahte/gerçek etiketi) belirleyelim
y = df['flagged']

print(f"Öznitelik matrisi boyutu: {X.shape}")
from sklearn.model_selection import train_test_split

# Verinin %80'ini eğitim (train), %20'sini test için ayıralım
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print(f"Eğitim verisi sayısı: {X_train.shape[0]}")
print(f"Test verisi sayısı: {X_test.shape[0]}")

from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. SVM Modelini Tanımlama
# Raporda SVM kullanılması planlandığı için SVC sınıfını kullanıyoruz
print("Model eğitiliyor, bu işlem veri setinin boyutuna göre biraz vakit alabilir...")
model = SVC(kernel='linear') # Metin sınıflandırma için genellikle doğrusal (linear) çekirdek kullanılır [cite: 42]

# 2. Modeli Eğitme
model.fit(X_train, y_train)
print("Eğitim tamamlandı!")

# 3. Test Verisi ile Tahmin Yapma
y_pred = model.predict(X_test)

# 4. Performans Analizi (Raporunuzda beklenen sonuçlar kısmı için)
print("\n--- Model Performans Sonuçları ---")
print(f"Genel Doğruluk (Accuracy): {accuracy_score(y_test, y_pred):.2f}")
print("\nDetaylı Sınıflandırma Raporu (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred))

# 5. Karmaşıklık Matrisi (Confusion Matrix)
print("--- Karmaşıklık Matrisi ---")
print(confusion_matrix(y_test, y_pred))