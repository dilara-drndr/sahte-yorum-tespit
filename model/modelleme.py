#   23100011051 Rahime KAYA

import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.metrics import roc_curve, auc

#   test - train veri setlerini okuma
print("-" *50)
print("Test ve Train Veri Setleri Yükleniyor...")
print("-" *50)

train_df = pd.read_csv("C:\\YZG_proje\\veri_hazirlik\\new_data_train.csv", sep='\t', on_bad_lines='skip')
test_df  = pd.read_csv("C:\\YZG_proje\\veri_hazirlik\\new_data_test.csv",  sep='\t', on_bad_lines='skip')

# gerekli sutunlari secme
train_df = train_df[['reviewContent', 'flagged']].dropna()
test_df  = test_df[['reviewContent', 'flagged']].dropna()

print(f"Eğitim(train) verisi: {len(train_df)} satır")
print(f"Test verisi  : {len(test_df)} satır")

#   metin temizleme, metni kucuk harfe cevirir, stop wordsleri kaldirir
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
 
def metin_temizle(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)
 
train_df['temiz_yorum'] = train_df['reviewContent'].apply(metin_temizle)
test_df['temiz_yorum']  = test_df['reviewContent'].apply(metin_temizle)
 
print("\nMetin temizleme tamamlandı.")

#   tf-idf vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=2)

#   data leakage olmasin diye train fit edilir, test fit edilmez
X_train = vectorizer.fit_transform(train_df['temiz_yorum'])
X_test  = vectorizer.transform(test_df['temiz_yorum'])

y_train = train_df['flagged']
y_test  = test_df['flagged']

print(f"\nEğitim öznitelik matrisi boyutu : {X_train.shape}")
print(f"Test öznitelik matrisi boyutu   : {X_test.shape}")

#   SVM ve Naive Bayes egitimi
print("\n" + "-" * 50)
print("Modeller eğitiliyor...")
print("-" * 50)

#   SVM
print("\n[1/2] SVM modeli eğitiliyor...")
#   hiperparametre
param_grid = {
    'C': [0.1, 1, 2, 5],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid_search = GridSearchCV(
    SVC(),
    param_grid,
    cv=3,
    scoring='f1_weighted',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
svm_model = grid_search.best_estimator_   # en iyi model
print("\nEn iyi SVM parametreleri:")
print(grid_search.best_params_)

svm_tahmin = svm_model.predict(X_test)   # tahmin
svm_score = svm_model.decision_function(X_test)
print("SVM eğitimi tamamlandı.")

#   Naive Bayes
print("\n[2/2] Naive Bayes modeli eğitiliyor...")
nb_model = MultinomialNB(alpha=0.5)
nb_model.fit(X_train, y_train)
nb_tahmin = nb_model.predict(X_test)
nb_score = nb_model.predict_proba(X_test)[:, 1]
print("Naive Bayes eğitimi tamamlandı.")

#   model performansi hesaplama fonksiyonu
def performans_hesapla(gercek, tahmin, model_adi):
    acc  = accuracy_score(gercek, tahmin)
    prec = precision_score(gercek, tahmin, average='weighted', zero_division=0)
    rec  = recall_score(gercek, tahmin, average='weighted', zero_division=0)
    f1   = f1_score(gercek, tahmin, average='weighted', zero_division=0)

    print(f"\n{'-'*70}")
    print(f"  {model_adi} Performans Sonuçları")
    print(f"{'-'*70}")
    print(f"  Accuracy (doğruluk)  : {acc:.4f}")
    print(f"  Precision (kesinlik) : {prec:.4f}")
    print(f"  Recall (duyarlılık)    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Detaylı Sınıflandırma Raporu:")
    print(classification_report(gercek, tahmin, zero_division=0))

    return {"Model": model_adi, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}

print("\n" + "-" * 50)
print("Modellerin Performans Sonuçları")
print("-" * 50)

svm_sonuc = performans_hesapla(y_test, svm_tahmin, "SVM")
nb_sonuc  = performans_hesapla(y_test, nb_tahmin,  "Naive Bayes (Multinomial)")

#   karsilastirma tablosu
karsilastirma_df = pd.DataFrame([svm_sonuc, nb_sonuc]).set_index("Model")

print("\n" + "-" * 50)
print("Karşılaştırma Tablosu")
print("-" *50)
print(karsilastirma_df.to_string())

#   grafikler
fig1, ax = plt.subplots(figsize=(8, 5))
fig1.suptitle("Sahte Yorum Tespit Sistemi — Model Metrik Karşılaştırması", fontsize=14, fontweight='bold')

#   cubuk grafigi
metrikler = ["Accuracy", "Precision", "Recall", "F1-Score"]
x = range(len(metrikler))
width = 0.35

ax.bar([i - width/2 for i in x], karsilastirma_df.loc["SVM"],
            width, label='SVM', color='lightblue')
ax.bar([i + width/2 for i in x], karsilastirma_df.loc["Naive Bayes (Multinomial)"],
            width, label='Naive Bayes (Multinomial)', color='lightgreen')
ax.set_xticks(list(x))
ax.set_xticklabels(metrikler)
ax.set_ylim(0, 1.1)
ax.legend()
ax.set_ylabel("Değer")

plt.tight_layout()
plt.savefig("C:\\YZG_proje\\modelleme\\metrik_karsilastirma.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nGrafik 'metrik_karsilastirma.png' olarak kaydedildi.")

for i, v in enumerate(karsilastirma_df.loc["SVM"]):
    ax.text(i - width/2, v + 0.01, f"{v:.2f}", ha='center', fontsize=8)
for i, v in enumerate(karsilastirma_df.loc["Naive Bayes (Multinomial)"]):
    ax.text(i + width/2, v + 0.01, f"{v:.2f}", ha='center', fontsize=8)

#   roc egrisi
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_score)
roc_auc_svm = auc(fpr_svm, tpr_svm)

fpr_nb, tpr_nb, _ = roc_curve(y_test, nb_score)
roc_auc_nb = auc(fpr_nb, tpr_nb)

plt.figure(figsize=(7, 6))

plt.plot(fpr_svm, tpr_svm, label=f"SVM (AUC = {roc_auc_svm:.2f})")
plt.plot(fpr_nb, tpr_nb, label=f"Naive Bayes (AUC = {roc_auc_nb:.2f})")

plt.plot([0, 1], [0, 1], 'k--')  # random line

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Karşılaştırması")
plt.legend()

plt.savefig("C:\\YZG_proje\\modelleme\\roc_karsilastirma.png",
            dpi=150, bbox_inches='tight')

plt.show()

print("\nROC eğrisi 'roc_karsilastirma.png' olarak kaydedildi.")

#   confusion matrix karsilastirma
fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("Sahte Yorum Tespit Sistemi — Karmaşıklık Matrisi Karşılaştırması", fontsize=13, fontweight='bold')

#   SVM confusion matrix
cm_svm = confusion_matrix(y_test, svm_tahmin)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title("SVM")
axes[0].set_xlabel("Tahmin Edilen")
axes[0].set_ylabel("Gerçek")

#   Naive Bayes confusion matrix
cm_nb = confusion_matrix(y_test, nb_tahmin)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title("Naive Bayes (Multinomial)")
axes[1].set_xlabel("Tahmin Edilen")
axes[1].set_ylabel("Gerçek")

plt.tight_layout()
plt.savefig("C:\\YZG_proje\\modelleme\\cm_karsilastirma.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nGrafik 'cm_karsilastirma.png' olarak kaydedildi.")

#   modelleri kaydetme
import pickle

with open("C:\\YZG_proje\\modelleme\\svm_model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

with open("C:\\YZG_proje\\modelleme\\nb_model.pkl", "wb") as f:
    pickle.dump(nb_model, f)

with open("C:\\YZG_proje\\modelleme\\vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModeller ve vectorizer kaydedildi:")
print("  → svm_model.pkl")
print("  → nb_model.pkl")
print("  → vectorizer.pkl")
print("\n" + "-" * 100)
print("Sahte Yorum Tespit Sistemi için SVM ve Naive Bayes modeli eğitildi ve karşılaştırılması yapıldı.")
print("-" * 100)