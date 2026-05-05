import os
import glob
import librosa
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

class EmotionRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SES DUYGU ANALİZİ")
        self.root.geometry("1100x750")
        
        # Ana arkaplan rengi (Açık Pembe / MistyRose)
        self.root.configure(bg="#FFE4E1")
        
        self.dataset_path = ""
        self.audio_files = []
        self.features_list = []
        self.labels_list = []
        
        # class_weight='balanced' eklendi (Az olan seslere daha çok odaklanması için)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        
        # Sözlük Genişletildi
        self.emotion_map = {
            'sad': 'Sad', 'üzgün': 'Sad', 'uzgun': 'Sad',
            'happy': 'Happy', 'mutlu': 'Happy',
            'furious': 'Angry', 'angry': 'Angry', 'öfkeli': 'Angry', 'ofkeli': 'Angry', 'kızgın': 'Angry', 'kizgin': 'Angry',
            'neutral': 'Neutral', 'nötr': 'Neutral', 'notr': 'Neutral',
            'shocked': 'Shocked', 'şaşkın': 'Shocked', 'saskin': 'Shocked'
        }
        
        self.setup_ui()

    def setup_ui(self):
        # Sol Panel (Kontroller ve Liste)
        left_frame = tk.Frame(self.root, width=320, bg="#FFE4E1")
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        # Buton Rengi (Koyu Pembe / HotPink)
        btn_load = tk.Button(left_frame, text="Dataset Klasörünü Seç", command=self.load_dataset, bg="#FF69B4", fg="white", font=("Arial", 11, "bold"), activebackground="#FF1493", activeforeground="white")
        btn_load.pack(pady=10, fill=tk.X)
        
        self.status_var = tk.StringVar()
        self.status_var.set("Durum: Klasör bekleniyor...")
        lbl_status = tk.Label(left_frame, textvariable=self.status_var, bg="#FFE4E1", fg="#333333", wraplength=300, font=("Arial", 10))
        lbl_status.pack(pady=5)
        
        tk.Label(left_frame, text="İşlenen Ses Dosyaları (Tıklayınız):", bg="#FFE4E1", fg="#333333", font=("Arial", 10, "bold")).pack(pady=5, anchor="w")
        
        # Dosya Listesi (Çok uçuk pembe arka plan, seçilince koyu pembe)
        self.listbox = tk.Listbox(left_frame, height=30, font=("Arial", 9), bg="#FFF0F5", selectbackground="#FF69B4", selectforeground="white")
        self.listbox.pack(fill=tk.BOTH, expand=True)
        self.listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        # Sağ Panel (Grafikler ve Sonuçlar)
        self.right_frame = tk.Frame(self.root, bg="#FFE4E1")
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tahmin Sonucu Gösterimi (Pembe Kutu)
        result_container = tk.Frame(self.right_frame, bg="#FFC0CB", bd=2, relief=tk.GROOVE)
        result_container.pack(fill=tk.X, pady=10, padx=10)
        
        self.result_var = tk.StringVar()
        self.result_var.set("Gerçek Duygu: - | Tahmin Edilen: -")
        self.lbl_result = tk.Label(result_container, textvariable=self.result_var, font=("Arial", 16, "bold"), bg="#FFC0CB", fg="#333333", pady=15)
        self.lbl_result.pack()
        
        # Grafik Alanı (Arka planı arayüze uydurmak için facecolor eklendi)
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(7, 6), facecolor="#FFE4E1")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def extract_emotion_from_filename(self, filename):
        name = os.path.basename(filename).lower()
        for key, val in self.emotion_map.items():
            if key in name:
                return val
        return "Unknown"

    def extract_features(self, file_path):
        try:
            y, sr = librosa.load(file_path, sr=22050, duration=3.0)
            
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc.T, axis=0)
            mfcc_std = np.std(mfcc.T, axis=0) 
            
            zcr = librosa.feature.zero_crossing_rate(y)
            zcr_mean = np.mean(zcr)
            
            rms = librosa.feature.rms(y=y)
            rms_mean = np.mean(rms)
            
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
            
            features = np.hstack((mfcc_mean, mfcc_std, zcr_mean, rms_mean, pitch_mean))
            return features, y, sr
        except Exception as e:
            print(f"Okunamayan Dosya Atlandı: {os.path.basename(file_path)}")
            return None, None, None

    def load_dataset(self):
        self.dataset_path = filedialog.askdirectory()
        if not self.dataset_path:
            return
            
        self.listbox.delete(0, tk.END)
        self.audio_files = []
        self.features_list = []
        self.labels_list = []
        
        wav_files = glob.glob(os.path.join(self.dataset_path, '**', '*.wav'), recursive=True)
        
        if not wav_files:
            messagebox.showwarning("Uyarı", "Seçilen klasörde .wav dosyası bulunamadı!")
            return
            
        self.status_var.set(f"Öznitelikler Çıkarılıyor... Lütfen Bekleyin.")
        self.root.update()
        
        print("\n" + "-" * 60)
        print("FAZ 1 (V2.0): ÖZNİTELİK ÇIKARIMI VE MODEL EĞİTİMİ BAŞLIYOR...")
        print("-" * 60)
        
        unknown_count = 0
        for i, file in enumerate(wav_files):
            label = self.extract_emotion_from_filename(file)
            if label == "Unknown":
                unknown_count += 1
                continue
                
            features, _, _ = self.extract_features(file)
            if features is not None:
                self.features_list.append(features)
                self.labels_list.append(label)
                self.audio_files.append(file)
                self.listbox.insert(tk.END, os.path.basename(file))
                
            if i % 20 == 0:
                self.status_var.set(f"İşleniyor: {i}/{len(wav_files)} dosya okundu...")
                self.root.update()
                
        print(f"\nBilgi: İsminden duygusu anlaşılamayan {unknown_count} dosya atlandı.")
        
        if len(self.features_list) == 0:
            messagebox.showerror("Hata", "Hiçbir dosya işlenemedi. İsimlendirmeleri kontrol edin.")
            return

        self.status_var.set("Model Eğitiliyor... (Random Forest)")
        self.root.update()
        self.train_and_evaluate_model()

    def train_and_evaluate_model(self):
        X = np.array(self.features_list)
        y = np.array(self.labels_list)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        correct_preds = sum(y_test == y_pred)
        total_preds = len(y_test)
        total_data = len(X)
        
        # --- YENİ EKLENEN KISIM: Duygu (Sınıf) Bazlı Hesaplamalar ---
        unique_classes = np.unique(y_test)
        class_stats = [] # Her sınıfın analiz verilerini tutacak liste
        
        for cls in unique_classes:
            total_cls = np.sum(y_test == cls)
            correct_cls = np.sum((y_test == cls) & (y_pred == cls))
            incorrect_cls = total_cls - correct_cls
            accuracy_cls = (correct_cls / total_cls) * 100 if total_cls > 0 else 0
            
            class_stats.append((cls, total_cls, correct_cls, incorrect_cls, accuracy_cls))
        # -------------------------------------------------------------
        
        print("\n" + "="*60)
        print(f"Eğitime Katılan Toplam Veri: {total_data} Ses Dosyası")
        print(f"Test Seti Boyutu (%20): {total_preds} Ses Dosyası")
        print(f"Genel Başarı Oranı (Accuracy): %{acc * 100:.2f}")
        print("="*60)
        
        # Terminale Detaylı Tabloyu Yazdırma
        print("\n--- SINIF BAZLI DETAYLI ANALİZ TABLOSU ---")
        print(f"{'Duygu':<12} | {'Toplam':<8} | {'Doğru':<8} | {'Yanlış':<8} | {'Doğruluk Oranı'}")
        print("-" * 65)
        for stat in class_stats:
            print(f"{stat[0]:<12} | {stat[1]:<8} | {stat[2]:<8} | {stat[3]:<8} | %{stat[4]:.2f}")
        print("-" * 65)
        
        self.status_var.set(f"Hazır. (Doğruluk: %{acc*100:.1f}) | {total_data} dosya işlendi.")
        
        self.result_var.set("Sonucu görmek için soldaki listeden bir sese tıklayın.")
        self.lbl_result.config(fg="#333333")
        
        # Yeni Arayüz Tablosunu Çağırma
        self.show_results_table(acc, total_data, class_stats)

    # YENİ FONKSİYON: Analiz Sonuçlarını Pop-up Tablo Olarak Gösterir
    def show_results_table(self, acc, total_data, class_stats):
        table_window = tk.Toplevel(self.root)
        table_window.title("Detaylı Duygu Analizi Sonuçları")
        table_window.geometry("700x350")
        table_window.configure(bg="#FFE4E1")

        lbl_summary = tk.Label(table_window, text=f"Genel Başarı Oranı: %{acc*100:.2f}  |  İşlenen Toplam Dosya: {total_data}", font=("Arial", 12, "bold"), bg="#FFE4E1", fg="#333")
        lbl_summary.pack(pady=10)

        # Tablo Stili
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview.Heading", font=("Arial", 10, "bold"), background="#FF69B4", foreground="white")
        style.configure("Treeview", font=("Arial", 10), rowheight=25, background="#FFF0F5", fieldbackground="#FFF0F5")
        style.map('Treeview', background=[('selected', '#FF1493')])

        columns = ("Duygu", "Toplam", "Doğru", "Yanlış", "Oran")
        tree = ttk.Treeview(table_window, columns=columns, show="headings", height=8)

        # Sütunları Tanımlama
        tree.heading("Duygu", text="Duygu Durumu")
        tree.column("Duygu", anchor=tk.CENTER, width=120)

        tree.heading("Toplam", text="Toplam Test Edilen")
        tree.column("Toplam", anchor=tk.CENTER, width=130)

        tree.heading("Doğru", text="Doğru Bilinen")
        tree.column("Doğru", anchor=tk.CENTER, width=110)

        tree.heading("Yanlış", text="Yanlış Bilinen")
        tree.column("Yanlış", anchor=tk.CENTER, width=110)

        tree.heading("Oran", text="Doğruluk Oranı (%)")
        tree.column("Oran", anchor=tk.CENTER, width=150)

        # Hesaplanan verileri tabloya ekleme
        for stat in class_stats:
            duygu = stat[0]
            toplam = stat[1]
            dogru = stat[2]
            yanlis = stat[3]
            oran = f"%{stat[4]:.2f}"
            tree.insert("", tk.END, values=(duygu, toplam, dogru, yanlis, oran))

        tree.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)
        
        btn_close = tk.Button(table_window, text="Kapat", command=table_window.destroy, bg="#FF69B4", fg="white", font=("Arial", 10, "bold"))
        btn_close.pack(pady=10)

    def on_file_select(self, event):
        selection = self.listbox.curselection()
        if not selection:
            return
            
        index = selection[0]
        file_path = self.audio_files[index]
        true_label = self.labels_list[index]
        features = self.features_list[index]
        
        pred_label = self.model.predict([features])[0]
        
        # Doğruysa Yeşil, Yanlışsa Kırmızı tonu
        color = "#006400" if true_label == pred_label else "#B22222"
        durum_metni = "✅ DOĞRU" if true_label == pred_label else "❌ YANLIŞ"
        self.result_var.set(f"Gerçek: {true_label}  |  Tahmin Edilen: {pred_label}  ({durum_metni})")
        self.lbl_result.config(fg=color)
        
        self.plot_audio(file_path)

    def plot_audio(self, file_path):
        y, sr = librosa.load(file_path, sr=22050)
        
        self.ax1.clear()
        self.ax2.clear()
        
        # Grafik arkaplanlarını da açık pembe yapalım
        self.ax1.set_facecolor("#FFF0F5")
        self.ax2.set_facecolor("#FFF0F5")
        
        librosa.display.waveshow(y, sr=sr, ax=self.ax1, color='#FF1493') # Dalga formunu da koyu pembe yaptık
        self.ax1.set_title(f"Zaman Düzlemi - Ses Dalga Formu", fontsize=10)
        self.ax1.set_xlabel("Zaman (s)", fontsize=8)
        self.ax1.set_ylabel("Genlik", fontsize=8)
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        img = librosa.display.specshow(mfccs, x_axis='time', ax=self.ax2, cmap='magma')
        self.ax2.set_title("MFCC (Mel-Frequency Cepstral Coefficients)", fontsize=10)
        self.ax2.set_xlabel("Zaman (s)", fontsize=8)
        self.ax2.set_ylabel("MFCC Katsayıları", fontsize=8)
        
        self.fig.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionRecognitionApp(root)
    root.mainloop()