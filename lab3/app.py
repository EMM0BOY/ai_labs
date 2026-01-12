import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from PIL import Image, ImageTk

# ================== НАСТРОЙКИ ==================

BG = "#f5f7fa"
CARD = "#ffffff"
PRIMARY = "#1976d2"
ACCENT = "#2e7d32"
WARN = "#c62828"

SIMILARITY_THRESHOLD = 0.55

# ================== ВСПОМОГАТЕЛЬНОЕ ==================

def imread_unicode(path):
    with open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

# ================== ПРИЗНАКИ ==================

def extract_features(image):
    image = cv2.resize(image, (128, 128))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2)
    )

    mean_color = image.mean(axis=(0, 1)) / 255.0
    return np.hstack([hog_features, mean_color])

# ================== ОБУЧЕНИЕ ==================

def load_dataset():
    X, y = [], []
    for label in os.listdir("train"):
        folder = os.path.join("train", label)
        for file in os.listdir(folder):
            img = imread_unicode(os.path.join(folder, file))
            if img is None:
                continue
            X.append(extract_features(img))
            y.append(label)
    return np.array(X), np.array(y)

X, y = load_dataset()

scaler = StandardScaler()
X = scaler.fit_transform(X)

nn = NearestNeighbors(n_neighbors=min(7, len(X)))
nn.fit(X)

# ================== АНАЛИЗ ЦВЕТА ==================

def analyze_color(image):
    avg = image.mean(axis=(0, 1))
    b, g, r = avg

    if r > g and r > b:
        color = "красного оттенка"
    elif g > r and g > b:
        color = "зелёного оттенка"
    elif b > r and b > g:
        color = "синего оттенка"
    else:
        color = "нейтрального оттенка"

    brightness = "светлый" if avg.mean() > 130 else "тёмный"
    return brightness, color

# ================== ЭКСПЕРТ: КОШАЧЬЯ МОРДА ==================

def is_cat_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    texture = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 100, 200).mean()

    h, w = gray.shape
    aspect_ratio = w / h

    if texture > 650 and edges > 45 and 0.8 < aspect_ratio < 1.2:
        return True
    return False

# ================== ЭКСПЕРТНЫЕ ПРАВИЛА ==================

def expert_adjustment(image, similarity):
    h, w, _ = image.shape
    area = h * w

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    texture = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 100, 200).mean()
    saturation = hsv[:, :, 1].mean()

    # ---- CAR ----
    if "car" in similarity:
        if texture < 300:
            similarity["car"] += 0.15
        if edges > 35:
            similarity["car"] += 0.10
        if saturation > 60:
            similarity["car"] += 0.05

    # ---- PLANE ----
    if "plane" in similarity:
        if texture < 250:
            similarity["plane"] += 0.15
        if area > 400000:
            similarity["plane"] += 0.10

    # ---- DOG ----
    if "dog" in similarity:
        if texture > 400:
            similarity["dog"] += 0.10
        if area > 300000:
            similarity["dog"] += 0.05

    # ---- CAT (мягко, финал решает is_cat_face) ----
    if "cat" in similarity:
        if texture > 500:
            similarity["cat"] += 0.10

    return similarity

# ================== GUI ==================

class SmartRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Интеллектуальная система распознавания изображений")
        self.root.geometry("760x760")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        tk.Label(
            root,
            text="Интеллектуальная система\nраспознавания объектов",
            font=("Segoe UI", 18, "bold"),
            bg=BG,
            fg=PRIMARY
        ).pack(pady=15)

        self.card = tk.Frame(root, bg=CARD)
        self.card.pack(padx=20, pady=10, fill="both", expand=True)

        self.img_label = tk.Label(self.card, bg=CARD)
        self.img_label.pack(pady=15)

        btns = tk.Frame(self.card, bg=CARD)
        btns.pack()

        tk.Button(
            btns, text="Загрузить изображение",
            bg=PRIMARY, fg="white", relief="flat",
            command=self.load_image
        ).pack(side="left", padx=5)

        tk.Button(
            btns, text="Анализировать",
            bg=ACCENT, fg="white", relief="flat",
            command=self.analyze
        ).pack(side="left", padx=5)

        self.status = tk.Label(self.card, font=("Segoe UI", 13, "bold"), bg=CARD)
        self.status.pack(pady=10)

        self.sim_frame = tk.Frame(self.card, bg=CARD)
        self.sim_frame.pack(pady=10)

        self.desc = tk.Label(
            self.card, wraplength=680, justify="left",
            bg=CARD, font=("Segoe UI", 11)
        )
        self.desc.pack(pady=15)

    def load_image(self):
        self.path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.png *.jpeg")]
        )
        if not self.path:
            return

        img = Image.open(self.path).resize((300, 300))
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.tk_img)

        self.cv_img = imread_unicode(self.path)
        if self.cv_img is None:
            messagebox.showerror("Ошибка", "Не удалось загрузить изображение")
            return

        self.status.config(text="")
        self.desc.config(text="")
        for w in self.sim_frame.winfo_children():
            w.destroy()

    def analyze(self):
        feat = extract_features(self.cv_img)
        feat = scaler.transform([feat])

        distances, indices = nn.kneighbors(feat)
        labels = y[indices[0]]
        distances = distances[0]

        similarity = {}
        for lbl, dist in zip(labels, distances):
            sim = 1 / (1 + dist)
            similarity[lbl] = max(similarity.get(lbl, 0), sim)

        similarity = expert_adjustment(self.cv_img, similarity)

        total = sum(similarity.values())
        for k in similarity:
            similarity[k] /= total

        # ===== ФИНАЛЬНОЕ РЕШЕНИЕ =====
        if is_cat_face(self.cv_img):
            best = "cat"
        else:
            best = max(similarity, key=similarity.get)

        score = similarity.get(best, 0)

        for w in self.sim_frame.winfo_children():
            w.destroy()

        for cls, val in similarity.items():
            row = tk.Frame(self.sim_frame, bg=CARD)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=cls, width=10, bg=CARD).pack(side="left")
            bar = ttk.Progressbar(row, length=300, maximum=100)
            bar["value"] = val * 100
            bar.pack(side="left", padx=5)
            tk.Label(row, text=f"{val*100:.1f}%", bg=CARD).pack(side="left")

        bright, color = analyze_color(self.cv_img)

        if score >= SIMILARITY_THRESHOLD:
            self.status.config(
                text=f"Объект распознан: {best}",
                fg=ACCENT
            )
        else:
            self.status.config(
                text=f"С учётом визуальных признаков объект вероятнее всего является {best}",
                fg=PRIMARY
            )

        self.desc.config(
            text=(
                f"Тип объекта: {best}\n"
                f"Внешний вид: {bright}, {color}.\n\n"
                f"Решение получено на основе комбинации "
                f"машинного обучения и экспертных правил."
            )
        )

# ================== ЗАПУСК ==================

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartRecognitionApp(root)
    root.mainloop()
