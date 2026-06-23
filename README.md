# Sahte Yorum Tespit Sistemi

Ürün/yorum metinlerinin **sahte (fake)** mi yoksa **gerçek** mi olduğunu makine öğrenmesi ile tahmin eden bir projedir. Metinler TF-IDF ile vektörleştirilip SVM ve Naive Bayes modelleriyle sınıflandırılır; sonuçlar basit bir web arayüzü üzerinden test edilebilir.

## Proje Yapısı

```
sahte-yorum-tespit/
├── data/
│   ├── new_data_train.csv      (repoya dahil değil, .gitignore'da)
│   └── new_data_test.csv       (repoya dahil değil, .gitignore'da)
├── model/
│   ├── modelleme.py             # Model eğitimi ve değerlendirme
│   ├── vectorizer.pkl           # Eğitilmiş TF-IDF vectorizer
│   ├── svm_model.pkl            # Eğitilmiş SVM modeli
│   ├── nb_model.pkl             # Eğitilmiş Naive Bayes modeli
│   ├── metrik_karsilastirma.*   # Model performans karşılaştırması
│   ├── roc_karsilastirma.png    # ROC eğrisi karşılaştırması
│   └── cm_karsilastirma.png     # Confusion matrix karşılaştırması
├── webapp/
│   ├── app.py                   # Flask uygulaması
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── *.pkl                    # Tahmin için kullanılan model dosyaları
├── preprocessing/
│   ├── main.py                  # Veri ön işleme
│   └── main_v2.py
├── .gitignore
└── README.md
```

## Kullanılan Teknolojiler

- **Python**
- **Scikit-learn** — TF-IDF Vectorizer, SVM, Naive Bayes
- **Flask** — web arayüzü
- **HTML / CSS / JavaScript** — istemci tarafı arayüz

## Modelleme

1. Veri seti (`new_data_train.csv`, `new_data_test.csv`) ön işleme adımlarından (`preprocessing/`) geçirilir.
2. Metinler **TF-IDF Vectorizer** ile sayısal vektörlere dönüştürülür.
3. **SVM** ve **Naive Bayes** modelleri eğitilir.
4. İki modelin performansı ROC eğrisi, confusion matrix ve diğer metriklerle karşılaştırılır.

## Web Arayüzünü Çalıştırma

```bash
cd webapp
pip install flask scikit-learn
python app.py
```

Tarayıcıdan `http://localhost:5000` adresine giderek arayüzü kullanabilirsiniz.

## Veri Seti

Veri setleri (`new_data_train.csv`, `new_data_test.csv`) dosya boyutu nedeniyle bu repoya dahil edilmemiştir. Projeyi çalıştırmak isteyenler kendi veri setlerini `data/` klasörüne eklemelidir.

## Katkıda Bulunanlar

Bu proje 3 kişilik bir ekip tarafından geliştirilmiştir:
- Veri ön işleme
- Model eğitimi ve değerlendirme
- Web arayüzü geliştirme
