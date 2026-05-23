import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt

from function_builder import FunctionBuilder
from optimizer import NelderMeadOptimizer

class AppUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Нелдер-Мид")
        self.root.geometry("600x550")
        
        style = ttk.Style()
        style.theme_use('clam')

        frame = ttk.LabelFrame(self.root, text="Параметры оптимизации", padding=(10, 10))
        frame.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame, text="Функция f(x):").grid(row=0, column=0, sticky="w")
        self.func_var = tk.StringVar(value="(x0 - 2)^2 + (x1 - 1)^2")
        ttk.Entry(frame, textvariable=self.func_var, width=40).grid(row=0, column=1, pady=5, sticky="w")
        ttk.Label(frame, text=" Используйте x0, x1, x2...", foreground="gray").grid(row=0, column=2, sticky="w")

        ttk.Label(frame, text="Начальная точка (через пробел):").grid(row=1, column=0, sticky="w")
        self.start_point_var = tk.StringVar(value="0.0 0.0")
        ttk.Entry(frame, textvariable=self.start_point_var).grid(row=1, column=1, pady=5, sticky="ew")

        ttk.Label(frame, text="Точность (tol):").grid(row=2, column=0, sticky="w")
        self.tol_var = tk.StringVar(value="1e-6")
        ttk.Entry(frame, textvariable=self.tol_var).grid(row=2, column=1, pady=5, sticky="ew")

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=10, pady=10)
        ttk.Button(btn_frame, text="Найти минимум", command=self.run_optimization).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Показать график", command=self.show_plot).pack(side="left", padx=5)

        columns = ("iter", "point", "value")
        self.tree = ttk.Treeview(self.root, columns=columns, show="headings", height=12)
        self.tree.heading("iter", text="Итерация")
        self.tree.heading("point", text="Точка (x0, x1...)")
        self.tree.heading("value", text="f(x)")
        self.tree.column("iter", width=80, anchor="center")
        self.tree.column("point", width=250, anchor="center")
        self.tree.column("value", width=150, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=10, pady=5)
        
        self.history = []

    def run_optimization(self):
        try:
            x0 = np.array([float(x) for x in self.start_point_var.get().split()])
            tol = float(self.tol_var.get())
            func_text = self.func_var.get()
            
            target_func = FunctionBuilder.build(func_text)
            target_func(x0) #тест запуск

            for item in self.tree.get_children():
                self.tree.delete(item)

            optimizer = NelderMeadOptimizer(target_func, tol=tol)
            best_point, best_val = optimizer.optimize(x0)
            self.history = optimizer.history
            
            for i, point, val in self.history:
                point_str = "[" + ", ".join([f"{p:.4f}" for p in point]) + "]"
                self.tree.insert("", "end", values=(i+1, point_str, f"{val:.6f}"))

            messagebox.showinfo("Готово", f"Минимум найден!\nТочка: {np.round(best_point, 4)}\nf(x) = {best_val:.6f}")
            
        except Exception as e:
            messagebox.showerror("Ошибка ввода", f"Проверьте формулу или начальную точку.\nДетали: {e}")

    def show_plot(self):
        if not self.history:
            messagebox.showwarning("Внимание", "Сначала запустите оптимизацию!")
            return
            
        iterations = [h[0] for h in self.history]
        values = [h[2] for h in self.history]

        plt.figure(figsize=(8, 5))
        plt.plot(iterations, values, marker='o', linestyle='-', color='b')
        plt.title("Сходимость алгоритма Нелдера-Мида")
        plt.xlabel("Номер итерации")
        plt.ylabel("Значение целевой функции f(x)")
        plt.grid(True, linestyle="--", alpha=0.7)
        
        if min(values) > 0 and (max(values) / min(values)) > 100:
            plt.yscale("log")
            
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = AppUI(root)
    root.mainloop()