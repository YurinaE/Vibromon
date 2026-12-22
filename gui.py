"""Графическое окно системы мониторинга вибрации (Tkinter + Matplotlib).

Запуск из папки проекта:
    python gui.py

Окно выполняет тот же цикл, что и main.py: проверка параметров и парольной
фразы -> приём и обработка сигнала -> шифрование и запись в БД -> чтение
и расшифровка. Результат показывается на графиках и в таблице записей из базы.
Tkinter входит в стандартный установщик Python, новых библиотек не нужно.
"""
import os
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from vibromon.config import VARIANTS, SystemConfig
from vibromon.crypto import DecryptionError, check_passphrase
from vibromon.pipeline import acquire_and_process
from vibromon.plots import C1, C2, C3, GRAY, CommaFormatter
from vibromon.storage import Repository

# база лежит рядом с программой, даже если окно запущено двойным щелчком
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "vibromon.db")


def num(x, digits=3):
    """Число с десятичной запятой для подписей в окне."""
    return f"{x:.{digits}f}".replace(".", ",")


def gnum(values):
    """Список чисел без лишних нулей: 2; 1,5; 0,75."""
    return "; ".join(f"{v:g}".replace(".", ",") for v in values)


def save_session(repo, cfg, res):
    """Записывает сессию в БД (значения шифруются в Repository), читает её обратно
    и расшифровывает. Возвращает номер сессии, записанные и прочитанные строки."""
    sensor = repo.conn.execute("SELECT id FROM sensors LIMIT 1").fetchone()
    if sensor is None:              # первый запуск: заполняем справочники
        uid = repo.add_user("efimova", "student@example.com")
        aid = repo.add_address("ул. Промышленная, 1", city="Таганрог", country="Россия",
                               latitude=47.2036, longitude=38.9446, ip="192.168.0.10")
        pid = repo.add_platform("Насосная станция №1", uid, aid)
        sid = repo.add_sensor("Вибродатчик подшипника насоса", "vibration", "мм/с", pid)
    else:
        sid = sensor[0]
    run_id = repo.start_run(sid, cfg.variant, cfg.fs_hz, cfg.adc_bits, "FIR",
                            f"taps={cfg.fir_taps};fc={cfg.cutoff}")
    n_rows = len(res.t) - res.metrics["fir_delay_samples"]   # хвост ещё не прошёл фильтр
    rows = [(i, float(res.t[i]), float(res.raw[i]), float(res.fir_aligned[i])) for i in range(n_rows)]
    repo.save_measurements(run_id, rows)
    back = repo.read_measurements(run_id)
    return run_id, rows, back


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Мониторинг вибрации насоса — ЛР 1–4")
        # размер окна не больше экрана (ноутбук, масштаб 125–150 %)
        w = min(1150, self.winfo_screenwidth() - 40)
        h = min(760, self.winfo_screenheight() - 80)
        self.geometry(f"{w}x{h}+10+10")
        self.minsize(900, 600)

        # --- верхняя панель: параметры запуска ---
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Вариант:").pack(side="left")
        self.variant = tk.StringVar(value="3")
        ttk.Combobox(top, textvariable=self.variant, width=4, state="readonly",
                     values=[str(v) for v in sorted(VARIANTS)]).pack(side="left", padx=(4, 16))
        ttk.Label(top, text="Парольная фраза БД (не короче 8 символов):").pack(side="left")
        self.password = tk.StringVar()
        entry = ttk.Entry(top, textvariable=self.password, show="•", width=22)
        entry.pack(side="left", padx=(4, 16))
        entry.bind("<Return>", lambda e: self.run())
        self.button = ttk.Button(top, text="Запустить", command=self.run)
        self.button.pack(side="left")

        # --- итоги запуска (те же строки, что печатает main.py) ---
        self.info = tk.StringVar(value="Выберите вариант, введите парольную фразу и нажмите «Запустить».")
        ttk.Label(self, textvariable=self.info, padding=(10, 0, 10, 6), justify="left",
                  font=("Segoe UI", 10)).pack(fill="x")

        # --- вкладки: сигнал, спектр, записи из БД ---
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.fig_sig, self.ax_sig = self._plot_tab(tabs, "Сигнал до и после обработки")
        self.fig_spec, self.ax_spec = self._plot_tab(tabs, "Спектр")
        tabs.add(self._db_tab(tabs), text="Записи в базе данных")

    def _plot_tab(self, tabs, title):
        frame = ttk.Frame(tabs)
        tabs.add(frame, text=title)
        fig = Figure(figsize=(8, 4.5), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        NavigationToolbar2Tk(canvas, frame).update()   # кнопки масштаба и сохранения картинки
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, ax

    def _db_tab(self, tabs):
        frame = ttk.Frame(tabs, padding=6)
        ttk.Label(frame, wraplength=1050, justify="left", text=(
            "Слева — значения после расшифровки (их видит программа, знающая парольную фразу). "
            "Справа — начало того, что реально хранится в столбце raw_enc: nonce 12 байт + шифртекст "
            "8 байт + тег GCM 16 байт = 36 байт. Без парольной фразы это набор случайных байтов.")
        ).pack(fill="x", pady=(0, 6))
        cols = ("seq", "t", "raw", "value", "blob")
        heads = ("№ отсчёта", "Время, с", "До обработки, мм/с", "После КИХ, мм/с", "raw_enc в БД (шестнадцатеричный вид)")
        widths = (80, 80, 140, 130, 480)
        self.table = ttk.Treeview(frame, columns=cols, show="headings")
        for c, h, w in zip(cols, heads, widths):
            self.table.heading(c, text=h)
            self.table.column(c, width=w, anchor="center" if c != "blob" else "w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        return frame

    # ------------------------------------------------------------------
    def run(self):
        """Полный цикл по нажатию «Запустить»."""
        self._clear()                 # результаты прошлого запуска убираем сразу
        cfg = SystemConfig(variant=int(self.variant.get()))
        errors = cfg.validate()
        if errors:
            messagebox.showerror("Ошибка параметров", "\n".join(errors))
            return
        passphrase = self.password.get()
        try:
            check_passphrase(passphrase)
        except ValueError as e:
            messagebox.showerror("Парольная фраза", f"{e}.")
            return

        self.config(cursor="watch")
        self.update()
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        repo = None
        try:
            repo = Repository(DB_PATH, passphrase)       # неверный пароль -> DecryptionError
            res = acquire_and_process(cfg)
            run_id, rows, back = save_session(repo, cfg, res)
            blobs = repo.conn.execute("SELECT raw_enc FROM measurements WHERE run_id = ? ORDER BY seq",
                                      (run_id,)).fetchall()
        except DecryptionError:
            messagebox.showerror("Парольная фраза",
                                 "Неверная парольная фраза (или данные в БД были изменены).\n"
                                 "Если пароль забыт, удалите файл data/vibromon.db — база создастся заново.")
            return
        except Exception as e:        # например, файл БД повреждён или занят
            messagebox.showerror("Ошибка", str(e))
            return
        finally:
            if repo is not None:
                repo.close()
            self.config(cursor="")

        m = res.metrics
        ok = all(abs(a[2] - b[2]) < 1e-12 and abs(a[3] - b[3]) < 1e-12 for a, b in zip(rows, back))
        self.info.set(
            f"Вариант {cfg.variant}: A = {gnum(cfg.amplitudes)} мм/с, F = {gnum(cfg.frequencies)} Гц, "
            f"fs = {gnum([cfg.fs_hz])} Гц, АЦП {cfg.adc_bits} бит.\n"
            f"Принято отсчётов: {m['n']} (обработано пакетами: {res.batches}), потеряно в буфере: {res.dropped}.\n"
            f"СКО от эталона: без обработки {num(m['rmse_raw'])}, EMA (N = {res.ema_n}) {num(m['rmse_ema'])}, "
            f"КИХ {num(m['rmse_fir'])} мм/с.\n"
            f"Сессия {run_id}: записано {len(rows)} зашифрованных отсчётов, прочитано и расшифровано "
            f"{len(back)}, совпадение: {'да' if ok else 'НЕТ'}.")
        self._draw_signal(res)
        self._draw_spectrum(res, cfg)
        self._fill_table(back, blobs)

    def _clear(self):
        self.info.set("")
        self.table.delete(*self.table.get_children())
        for fig, ax in ((self.fig_sig, self.ax_sig), (self.fig_spec, self.ax_spec)):
            ax.clear()
            fig.canvas.draw_idle()
        self.update()

    def _draw_signal(self, res):
        ax = self.ax_sig
        ax.clear()
        ax.plot(res.t, res.raw, color=GRAY, lw=0.9, label="после АЦП (с шумом)")
        ax.plot(res.t, res.ema, color=C2, lw=1.3, label=f"EMA, N = {res.ema_n}")
        ax.plot(res.t, res.fir_aligned, color=C1, lw=1.8, label="КИХ-фильтр (задержка компенсирована)")
        ax.plot(res.t, res.clean, color="black", lw=1.0, ls="--", label="эталон без шума")
        ax.set_xlim(0, 10)   # первые 10 с; остальное — кнопками панели (лупа, стрелки)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Виброскорость, мм/с")
        ax.legend(loc="upper right", ncol=2, fontsize=9)
        self._finish(self.fig_sig, ax)

    def _draw_spectrum(self, res, cfg):
        ax = self.ax_spec
        ax.clear()
        n = len(res.t) - res.metrics["fir_delay_samples"]          # без хвоста с NaN
        w = np.hanning(n)              # окно Ханна уменьшает «растекание» спектра
        n_fft = 8192                   # дополнение нулями: пики рисуются точнее
        freqs = np.fft.rfftfreq(n_fft, 1 / cfg.fs_hz)
        for x, color, label in ((res.raw[:n], GRAY, "до обработки"), (res.fir_aligned[:n], C1, "после КИХ-фильтра")):
            amp = 2 * np.abs(np.fft.rfft((x - np.mean(x)) * w, n_fft)) / w.sum()   # амплитуда в мм/с
            ax.plot(freqs, amp, color=color, lw=1.2, label=label)
        for f in cfg.frequencies:
            ax.axvline(f, color=C3, ls=":", lw=1.2)
        ax.axvline(cfg.cutoff, color=C2, ls="--", lw=1.2, label=f"частота среза {num(cfg.cutoff, 2)} Гц")
        ax.set_xlabel("Частота, Гц (точечные линии — частоты гармоник варианта)")
        ax.set_ylabel("Амплитуда, мм/с")
        ax.legend(loc="upper right", fontsize=9)
        self._finish(self.fig_spec, ax)

    @staticmethod
    def _finish(fig, ax):
        ax.xaxis.set_major_formatter(CommaFormatter())
        ax.yaxis.set_major_formatter(CommaFormatter())
        fig.tight_layout()
        fig.canvas.draw_idle()

    def _fill_table(self, back, blobs):
        self.table.delete(*self.table.get_children())
        for (seq, t, raw, value), (blob,) in zip(back, blobs):
            hex_str = " ".join(f"{b:02x}" for b in bytes(blob)[:16]) + f" … ({len(blob)} байт)"
            self.table.insert("", "end", values=(seq, num(t, 2), num(raw), num(value), hex_str))


if __name__ == "__main__":
    App().mainloop()
