import tkinter as tk
from tkinter import ttk, messagebox

BG_COLOR = "#f4f6f8"
CARD_COLOR = "#ffffff"
PRIMARY = "#1976d2"
ACCENT = "#2e7d32"
TEXT = "#263238"


# ---------- Загрузка базы знаний ----------

def load_kb(filename):
    with open(filename, encoding="cp1251") as f:
        lines = [line.strip() for line in f]

    i = 0
    while i < len(lines) and lines[i] != "":
        i += 1
    i += 1

    questions = []
    while i < len(lines) and lines[i] != "":
        if lines[i].lower() != "вопросы":
            questions.append(lines[i])
        i += 1
    i += 1

    hypotheses = []
    for line in lines[i:]:
        if not line:
            continue
        parts = line.split(",")
        name = parts[0]
        prob = float(parts[1])
        rules = {}

        j = 2
        while j + 2 < len(parts):
            q = int(parts[j])
            py = float(parts[j + 1])
            pn = float(parts[j + 2])
            rules[q] = (py, pn)
            j += 3

        hypotheses.append({
            "name": name,
            "prob": prob,
            "rules": rules
        })

    return questions, hypotheses


# ---------- Байес ----------

def bayes_update(p, py, pn, pe):
    yes = py * p
    no = pn * (1 - p)
    p_yes = yes / (yes + no) if yes + no != 0 else p

    yes = (1 - py) * p
    no = (1 - pn) * (1 - p)
    p_no = yes / (yes + no) if yes + no != 0 else p

    return p_yes * pe + p_no * (1 - pe)


def ku_to_prob(ku):
    return (ku + 5) / 10


# ---------- GUI ----------

class ExpertSystemGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Экспертная система — Определение цвета")
        self.root.geometry("640x480")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)

        self.questions, self.hypotheses = load_kb("baza.mkb")
        self.q_index = 0

        # Заголовок
        header = tk.Label(
            root,
            text="Экспертная система\nОпределение цвета",
            font=("Segoe UI", 18, "bold"),
            bg=BG_COLOR,
            fg=PRIMARY
        )
        header.pack(pady=15)

        # Карточка
        self.card = tk.Frame(root, bg=CARD_COLOR, bd=0)
        self.card.pack(padx=20, pady=10, fill="both", expand=True)

        self.question_label = tk.Label(
            self.card,
            text="",
            wraplength=560,
            font=("Segoe UI", 13),
            bg=CARD_COLOR,
            fg=TEXT,
            justify="center"
        )
        self.question_label.pack(pady=25)

        self.entry = ttk.Entry(self.card, width=10, font=("Segoe UI", 12), justify="center")
        self.entry.pack()

        hint = tk.Label(
            self.card,
            text="–5 — нет     0 — не знаю     5 — да",
            bg=CARD_COLOR,
            fg="gray",
            font=("Segoe UI", 10)
        )
        hint.pack(pady=5)

        self.answer_btn = tk.Button(
            self.card,
            text="Ответить",
            font=("Segoe UI", 11, "bold"),
            bg=PRIMARY,
            fg="white",
            activebackground="#1565c0",
            relief="flat",
            padx=20,
            pady=8,
            command=self.answer
        )
        self.answer_btn.pack(pady=15)

        self.progress = tk.Label(
            root,
            text="",
            bg=BG_COLOR,
            fg="gray",
            font=("Segoe UI", 10)
        )
        self.progress.pack(pady=5)

        self.show_question()

    def show_question(self):
        if self.q_index < len(self.questions):
            self.question_label.config(
                text=f"Вопрос {self.q_index + 1} из {len(self.questions)}\n\n{self.questions[self.q_index]}"
            )
            self.entry.delete(0, tk.END)
            self.progress.config(text=f"Шаг {self.q_index + 1} / {len(self.questions)}")
        else:
            self.finish()

    def answer(self):
        try:
            ku = int(self.entry.get())
            if ku < -5 or ku > 5:
                raise ValueError
        except:
            messagebox.showerror("Ошибка", "Введите целое число от -5 до 5")
            return

        pe = ku_to_prob(ku)
        qnum = self.q_index + 1

        for h in self.hypotheses:
            if qnum in h["rules"]:
                py, pn = h["rules"][qnum]
            else:
                py, pn = 0.5, 0.5
            h["prob"] = bayes_update(h["prob"], py, pn, pe)

        self.q_index += 1
        self.show_question()

    def finish(self):
        self.hypotheses.sort(key=lambda x: x["prob"], reverse=True)
        best = self.hypotheses[0]["name"]

        result = tk.Toplevel(self.root)
        result.title("Результат консультации")
        result.geometry("480x380")
        result.configure(bg=BG_COLOR)
        result.resizable(False, False)

        tk.Label(
            result,
            text="Наиболее вероятный цвет",
            font=("Segoe UI", 12),
            bg=BG_COLOR,
            fg=TEXT
        ).pack(pady=10)

        tk.Label(
            result,
            text=best,
            font=("Segoe UI", 20, "bold"),
            bg=BG_COLOR,
            fg=ACCENT
        ).pack(pady=5)

        tree = ttk.Treeview(
            result,
            columns=("color", "prob"),
            show="headings",
            height=8
        )
        tree.heading("color", text="Цвет")
        tree.heading("prob", text="Вероятность")
        tree.column("color", width=220, anchor="center")
        tree.column("prob", width=120, anchor="center")
        tree.pack(pady=15)

        for h in self.hypotheses:
            tree.insert("", tk.END, values=(h["name"], f"{h['prob']:.4f}"))

        ttk.Button(
            result,
            text="Выход",
            command=self.root.quit
        ).pack(pady=10)


# ---------- Запуск ----------

if __name__ == "__main__":
    root = tk.Tk()
    app = ExpertSystemGUI(root)
    root.mainloop()
