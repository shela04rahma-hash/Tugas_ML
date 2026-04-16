from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Data contoh (0 = bukan spam, 1 = spam)
emails = [
    "Diskon besar-besaran sekarang!!!",
    "Meeting besok jam 10",
    "Menang undian Rp 1 juta",
    "Halo, apa kabar?",
    "Promo terbatas klik sekarang",
    "Jangan lupa tugas besok",
    "Gratis voucher belanja",
    "Kapan kita kumpul?"
]

labels = [1, 0, 1, 0, 1, 0, 1, 0]

# Ubah teks jadi angka
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Bagi data training & testing
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

# Model Naive Bayes
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediksi
y_pred = model.predict(X_test)

# Evaluasi
print("Akurasi:", accuracy_score(y_test, y_pred))

# TEST manual
email_baru = ["Dapat hadiah gratis sekarang"]
email_vec = vectorizer.transform(email_baru)

prediksi = model.predict(email_vec)

if prediksi[0] == 1:
    print("Email ini SPAM")
else:
    print("Email ini BUKAN SPAM")