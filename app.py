import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen - TA 11 & 13",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS untuk tema profesional
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
    }
    h2 {
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Fungsi Auto-Labeling berdasarkan keyword
def auto_label_comment(comment):
    """
    Fungsi untuk memberikan label otomatis berdasarkan keyword
    Label 1 = Positif, Label 0 = Negatif
    """
    if pd.isna(comment) or comment == "":
        return 0
    
    comment_lower = str(comment).lower()
    
    # Kata-kata positif
    positive_keywords = ["amin", "doa", "sabar", "semoga", "alhamdulillah"]
    # Kata-kata negatif
    negative_keywords = ["maksiat", "parah", "bencana", "buruk", "sedih"]
    
    # Cek positif dulu
    for keyword in positive_keywords:
        if keyword in comment_lower:
            return 1
    
    # Cek negatif
    for keyword in negative_keywords:
        if keyword in comment_lower:
            return 0
    
    # Default: jika tidak ada keyword, return 0 (Negatif)
    return 0

# Fungsi Preprocessing untuk SVM (Menu 2)
def clean_text(text):
    """Membersihkan teks: hapus emoji, angka, mention"""
    if pd.isna(text):
        return ""
    
    text = str(text)
    # Hapus emoji
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        u"\U0001F680-\U0001F6FF"  # transport & map symbols
        u"\U0001F1E0-\U0001F1FF"  # flags
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    
    # Hapus mention (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Hapus angka
    text = re.sub(r'\d+', '', text)
    
    # Hapus karakter khusus berulang
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Hapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

@st.cache_data
def stem_text(text):
    """Stemming menggunakan Sastrawi (dengan cache)"""
    if pd.isna(text) or text == "":
        return ""
    
    stemmer = StemmerFactory().create_stemmer()
    return stemmer.stem(str(text))

def preprocess_svm(text):
    """Preprocessing lengkap untuk SVM"""
    # Cleaning
    cleaned = clean_text(text)
    
    # Tokenizing (split by space)
    tokens = cleaned.split()
    
    # Stopword removal
    stopword_factory = StopWordRemoverFactory()
    stopword_remover = stopword_factory.create_stop_word_remover()
    tokens = [stopword_remover.remove(token) for token in tokens]
    tokens = [t for t in tokens if t.strip() != ""]
    
    # Stemming (dengan cache)
    stemmed_tokens = [stem_text(token) for token in tokens]
    stemmed_tokens = [t for t in stemmed_tokens if t.strip() != ""]
    
    return " ".join(stemmed_tokens)

# Load dan prepare data
@st.cache_data
def load_data():
    """Load data dan tambahkan label"""
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    
    for encoding in encodings:
        try:
            df = pd.read_csv('TTCommentExporter-7581009891876277512-200-comments-replies.csv', 
                            encoding=encoding, engine='python')
            break
        except Exception as e:
            continue
    else:
        # Jika semua encoding gagal, coba dengan default
        df = pd.read_csv('TTCommentExporter-7581009891876277512-200-comments-replies.csv')
    
    # Tambahkan label
    df['Label'] = df['Comment'].apply(auto_label_comment)
    
    # Hapus baris dengan comment kosong
    df = df[df['Comment'].notna()]
    df = df[df['Comment'].astype(str).str.strip() != ""]
    
    return df

# Load data
df = load_data()

# Sidebar Menu
st.sidebar.title("📋 Menu Navigasi")
menu = st.sidebar.selectbox(
    "Pilih Tugas:",
    ["MENU 1: Klasifikasi Probabilistik (Naive Bayes)", 
     "MENU 2: Analisis Sentimen SVM"]
)

# ==================== MENU 1: NAIVE BAYES ====================
if menu == "MENU 1: Klasifikasi Probabilistik (Naive Bayes)":
    st.title("🎯 MENU 1: Klasifikasi Probabilistik (Naive Bayes)")
    st.markdown("---")
    
    # Prepare data untuk Naive Bayes
    X = df['Comment'].astype(str)
    y = df['Label']
    
    # Label Encoding pada target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Vectorization
    vectorizer = CountVectorizer(max_features=1000, min_df=2, max_df=0.95)
    X_vectorized = vectorizer.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Train model
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    y_pred = nb_model.predict(X_test)
    y_pred_proba = nb_model.predict_proba(X_test)
    
    # Tampilkan hasil preprocessing
    st.header("📊 1. Hasil Data Preprocessing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Label Encoding")
        encoding_df = pd.DataFrame({
            'Label Asli': y.unique(),
            'Label Encoded': le.transform(y.unique())
        })
        st.dataframe(encoding_df, use_container_width=True)
    
    with col2:
        st.subheader("Vectorization Info")
        st.write(f"**Jumlah Fitur:** {X_vectorized.shape[1]}")
        st.write(f"**Jumlah Dokumen:** {X_vectorized.shape[0]}")
        st.write(f"**Sparsity:** {(1.0 - X_vectorized.nnz / (X_vectorized.shape[0] * X_vectorized.shape[1])) * 100:.2f}%")
    
    # Tampilkan sample data setelah preprocessing
    st.subheader("Sample Data Setelah Preprocessing")
    sample_df = pd.DataFrame({
        'Comment': X[:10],
        'Label Asli': y[:10],
        'Label Encoded': y_encoded[:10]
    })
    st.dataframe(sample_df, use_container_width=True)
    
    # Confusion Matrix dan Accuracy
    st.header("📈 2. Confusion Matrix dan Accuracy Score")
    
    accuracy = accuracy_score(y_test, y_pred)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Negatif', 'Positif'],
                   yticklabels=['Negatif', 'Positif'])
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Aktual')
        ax.set_title('Confusion Matrix - Naive Bayes')
        st.pyplot(fig)
    
    with col2:
        st.metric("Accuracy Score", f"{accuracy*100:.2f}%")
        st.markdown("### Classification Report")
        report = classification_report(y_test, y_pred, 
                                      target_names=['Negatif', 'Positif'],
                                      output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)
    
    # Analisis Probabilitas
    st.header("🔮 3. Analisis Probabilitas")
    
    user_input = st.text_area("Masukkan teks untuk dianalisis:", 
                              placeholder="Contoh: semoga semua baik-baik saja, amin")
    
    if user_input:
        # Preprocess input
        input_vectorized = vectorizer.transform([user_input])
        proba = nb_model.predict_proba(input_vectorized)[0]
        prediction = nb_model.predict(input_vectorized)[0]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Prediksi", "Positif" if prediction == 1 else "Negatif")
        
        with col2:
            st.metric("Probabilitas Positif", f"{proba[1]*100:.2f}%")
        
        with col3:
            st.metric("Probabilitas Negatif", f"{proba[0]*100:.2f}%")
        
        # Analisis tingkat keyakinan
        max_proba = max(proba)
        confidence_level = "Sangat Yakin" if max_proba > 0.8 else "Yakin" if max_proba > 0.6 else "Ragu-ragu"
        confidence_color = "green" if max_proba > 0.6 else "orange" if max_proba > 0.4 else "red"
        
        st.markdown(f"""
        <div class="metric-card">
            <h4>Tingkat Keyakinan Model: <span style="color: {confidence_color}">{confidence_level}</span></h4>
            <p>Model memiliki keyakinan <strong>{max_proba*100:.2f}%</strong> terhadap prediksi ini.</p>
            <p>{"✅ Model cukup yakin dengan prediksi" if max_proba > 0.6 else "⚠️ Model ragu-ragu dengan prediksi"}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Visualisasi probabilitas
        fig, ax = plt.subplots(figsize=(8, 4))
        classes = ['Negatif', 'Positif']
        colors = ['#e74c3c', '#2ecc71']
        bars = ax.bar(classes, proba, color=colors, alpha=0.7)
        ax.set_ylabel('Probabilitas')
        ax.set_title('Distribusi Probabilitas')
        ax.set_ylim(0, 1)
        for i, (bar, prob) in enumerate(zip(bars, proba)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{prob*100:.2f}%', ha='center', va='bottom', fontweight='bold')
        st.pyplot(fig)
    
    # Simulasi Data Baru - Perbandingan 2 Input
    st.header("⚖️ 4. Simulasi Data Baru - Perbandingan Fitur")
    
    col1, col2 = st.columns(2)
    
    with col1:
        text1 = st.text_area("Input Teks 1:", 
                            value="semoga semua baik-baik saja, amin",
                            key="text1")
    
    with col2:
        text2 = st.text_area("Input Teks 2:", 
                            value="ini bencana yang sangat parah",
                            key="text2")
    
    if st.button("Bandingkan Fitur Dominan"):
        if text1 and text2:
            # Vectorize kedua teks
            texts_vectorized = vectorizer.transform([text1, text2])
            
            # Get feature names
            feature_names = vectorizer.get_feature_names_out()
            
            # Get probabilities
            proba1 = nb_model.predict_proba(texts_vectorized[0:1])[0]
            proba2 = nb_model.predict_proba(texts_vectorized[1:2])[0]
            
            # Get top features untuk masing-masing
            text1_features = texts_vectorized[0].toarray()[0]
            text2_features = texts_vectorized[1].toarray()[0]
            
            # Top features untuk text1
            top_indices1 = np.argsort(text1_features)[-10:][::-1]
            top_features1 = [(feature_names[i], text1_features[i]) 
                            for i in top_indices1 if text1_features[i] > 0]
            
            # Top features untuk text2
            top_indices2 = np.argsort(text2_features)[-10:][::-1]
            top_features2 = [(feature_names[i], text2_features[i]) 
                            for i in top_indices2 if text2_features[i] > 0]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader(f"📝 Teks 1: {text1[:30]}...")
                st.write(f"**Prediksi:** {'Positif' if proba1[1] > proba1[0] else 'Negatif'}")
                st.write(f"**Probabilitas Positif:** {proba1[1]*100:.2f}%")
                st.write("**Fitur Dominan:**")
                for feat, count in top_features1[:5]:
                    st.write(f"- {feat}: {count}")
            
            with col2:
                st.subheader(f"📝 Teks 2: {text2[:30]}...")
                st.write(f"**Prediksi:** {'Positif' if proba2[1] > proba2[0] else 'Negatif'}")
                st.write(f"**Probabilitas Positif:** {proba2[1]*100:.2f}%")
                st.write("**Fitur Dominan:**")
                for feat, count in top_features2[:5]:
                    st.write(f"- {feat}: {count}")
            
            # Perbandingan visual
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Plot untuk text1
            if top_features1:
                features1, counts1 = zip(*top_features1[:5])
                ax1.barh(features1, counts1, color='#3498db')
                ax1.set_title('Fitur Dominan - Teks 1')
                ax1.set_xlabel('Frekuensi')
            
            # Plot untuk text2
            if top_features2:
                features2, counts2 = zip(*top_features2[:5])
                ax2.barh(features2, counts2, color='#e74c3c')
                ax2.set_title('Fitur Dominan - Teks 2')
                ax2.set_xlabel('Frekuensi')
            
            plt.tight_layout()
            st.pyplot(fig)

# ==================== MENU 2: SVM ====================
elif menu == "MENU 2: Analisis Sentimen SVM":
    st.title("🤖 MENU 2: Analisis Sentimen SVM")
    st.markdown("---")
    
    # Preprocessing untuk SVM
    st.header("🔧 Preprocessing Komprehensif")
    
    # Tampilkan sample before/after
    st.subheader("Perbandingan Teks: Before vs After Preprocessing")
    
    sample_size = st.slider("Jumlah Sample:", 1, 10, 5)
    sample_indices = np.random.choice(len(df), sample_size, replace=False)
    
    preprocessing_results = []
    for idx in sample_indices:
        original = df.iloc[idx]['Comment']
        cleaned = clean_text(original)
        preprocessed = preprocess_svm(original)
        
        preprocessing_results.append({
            'Original': original,
            'After Cleaning': cleaned,
            'After Preprocessing (Stemming)': preprocessed
        })
    
    preprocessing_df = pd.DataFrame(preprocessing_results)
    st.dataframe(preprocessing_df, use_container_width=True)
    
    # Preprocess semua data
    with st.spinner("Memproses data... (ini mungkin memakan waktu beberapa saat)"):
        df['Comment_Processed'] = df['Comment'].apply(preprocess_svm)
    
    X = df['Comment_Processed']
    y = df['Label']
    
    # Feature Extraction: TF-IDF
    st.header("📊 Feature Extraction: TF-IDF Vectorizer")
    
    st.info("""
    **Mengapa TF-IDF?**
    - **TF (Term Frequency)**: Mengukur seberapa sering suatu kata muncul dalam dokumen
    - **IDF (Inverse Document Frequency)**: Mengukur seberapa jarang suatu kata muncul di seluruh dokumen
    - **Kombinasi**: Kata yang sering muncul di dokumen tertentu tapi jarang di dokumen lain akan mendapat bobot tinggi
    - **Keuntungan**: Lebih baik dari Count Vectorizer karena mengurangi bobot kata-kata umum yang tidak informatif
    """)
    
    # Pilihan kernel
    kernel_choice = st.selectbox("Pilih Kernel SVM:", ["Linear", "RBF"])
    
    # TF-IDF Vectorization
    tfidf_vectorizer = TfidfVectorizer(max_features=1000, min_df=2, max_df=0.95)
    X_tfidf = tfidf_vectorizer.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model dengan kernel yang dipilih
    if kernel_choice == "Linear":
        svm_model = SVC(kernel='linear', probability=True, random_state=42)
    else:
        svm_model = SVC(kernel='rbf', probability=True, random_state=42)
    
    with st.spinner(f"Training model dengan kernel {kernel_choice}..."):
        svm_model.fit(X_train, y_train)
        y_pred = svm_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
    
    # Eksperimen Kernel - Perbandingan
    st.header("🔬 Eksperimen Kernel: Perbandingan Akurasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"Kernel {kernel_choice}")
        st.metric("Accuracy", f"{accuracy*100:.2f}%")
    
    with col2:
        # Train model dengan kernel lain untuk perbandingan
        other_kernel = "RBF" if kernel_choice == "Linear" else "Linear"
        other_svm = SVC(kernel=other_kernel.lower(), probability=True, random_state=42)
        other_svm.fit(X_train, y_train)
        other_pred = other_svm.predict(X_test)
        other_accuracy = accuracy_score(y_test, other_pred)
        
        st.subheader(f"Kernel {other_kernel}")
        st.metric("Accuracy", f"{other_accuracy*100:.2f}%")
    
    # Visualisasi perbandingan
    fig, ax = plt.subplots(figsize=(8, 5))
    kernels = [kernel_choice, other_kernel]
    accuracies = [accuracy*100, other_accuracy*100]
    colors = ['#3498db', '#e74c3c']
    bars = ax.bar(kernels, accuracies, color=colors, alpha=0.7)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Perbandingan Akurasi Kernel SVM')
    ax.set_ylim(0, 100)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
               f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    st.pyplot(fig)
    
    # Confusion Matrix
    st.header("📈 Confusion Matrix")
    
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax,
               xticklabels=['Negatif', 'Positif'],
               yticklabels=['Negatif', 'Positif'])
    ax.set_xlabel('Prediksi')
    ax.set_ylabel('Aktual')
    ax.set_title(f'Confusion Matrix - SVM ({kernel_choice} Kernel)')
    st.pyplot(fig)
    
    # WordCloud untuk Sentimen Positif dan Negatif
    st.header("☁️ WordCloud - Analisis Sentimen")
    
    # Pisahkan teks berdasarkan label
    positive_texts = " ".join(df[df['Label'] == 1]['Comment_Processed'].astype(str))
    negative_texts = " ".join(df[df['Label'] == 0]['Comment_Processed'].astype(str))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sentimen Positif")
        if positive_texts.strip():
            wordcloud_pos = WordCloud(width=800, height=400, 
                                     background_color='white',
                                     colormap='Greens',
                                     max_words=100).generate(positive_texts)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud_pos, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.warning("Tidak ada data positif yang cukup")
    
    with col2:
        st.subheader("Sentimen Negatif")
        if negative_texts.strip():
            wordcloud_neg = WordCloud(width=800, height=400,
                                     background_color='white',
                                     colormap='Reds',
                                     max_words=100).generate(negative_texts)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud_neg, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.warning("Tidak ada data negatif yang cukup")
    
    # Analisis Error
    st.header("🔍 Analisis Error: Contoh Kalimat yang Salah Diprediksi")
    
    # Cari contoh yang salah diprediksi
    y_test_array = y_test.values
    misclassified_indices = np.where(y_pred != y_test_array)[0]
    
    if len(misclassified_indices) > 0:
        # Ambil contoh pertama yang salah
        error_idx = misclassified_indices[0]
        test_indices = y_test.index
        original_idx = test_indices[error_idx]
        
        original_text = df.iloc[original_idx]['Comment']
        predicted_label = y_pred[error_idx]
        actual_label = y_test_array[error_idx]
        
        st.warning(f"""
        **Kalimat yang Salah Diprediksi:**
        
        **Teks:** "{original_text}"
        
        **Label Aktual:** {'Positif' if actual_label == 1 else 'Negatif'}
        **Label Prediksi:** {'Positif' if predicted_label == 1 else 'Negatif'}
        
        **Kemungkinan Penyebab:**
        - Kalimat mungkin mengandung sarkasme atau ironi
        - Konteks yang ambigu
        - Kata-kata yang tidak ada dalam training data
        - Kombinasi kata yang jarang muncul
        """)
        
        # Tampilkan beberapa contoh error lainnya
        if len(misclassified_indices) > 1:
            st.subheader("Contoh Error Lainnya:")
            error_examples = []
            for i, err_idx in enumerate(misclassified_indices[1:min(6, len(misclassified_indices))]):
                orig_idx = test_indices[err_idx]
                error_examples.append({
                    'Teks': df.iloc[orig_idx]['Comment'][:100] + "...",
                    'Aktual': 'Positif' if y_test_array[err_idx] == 1 else 'Negatif',
                    'Prediksi': 'Positif' if y_pred[err_idx] == 1 else 'Negatif'
                })
            st.dataframe(pd.DataFrame(error_examples), use_container_width=True)
    else:
        st.success("Tidak ada error! Model memprediksi semua dengan benar! 🎉")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #7f8c8d; padding: 2rem;'>
    <p>Dibuat dengan ❤️ menggunakan Streamlit</p>
    <p>TA-11: Naive Bayes | TA-13: Support Vector Machine</p>
</div>
""", unsafe_allow_html=True)

