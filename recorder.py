"""
錄音 + GPU 語音轉文字 (faster-whisper)
- 按「開始錄音」錄音，「停止」後自動存成 WAV
- 按「轉文字」用 NVIDIA 顯示卡 (CUDA) 跑 Whisper，沒有 GPU 時自動改用 CPU
- 也可以「開啟音檔」轉現有的 wav/mp3/m4a 等檔案
"""
import os
import sys
import glob
import queue
import threading
import datetime
import wave
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext


# ---- 讓 Windows 找得到 pip 安裝的 CUDA DLL (nvidia-cublas-cu12 / nvidia-cudnn-cu12) ----
def _add_cuda_dll_paths():
    if os.name != "nt":
        return
    for sp in sys.path:
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


_add_cuda_dll_paths()

import numpy as np
import sounddevice as sd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(APP_DIR, "recordings")
os.makedirs(REC_DIR, exist_ok=True)

SAMPLE_RATE = 16000  # Whisper 用 16kHz
MODELS = ["large-v3-turbo", "large-v3", "medium", "small", "base"]
LANGS = {"中文": "zh", "英文": "en", "日文": "ja", "自動偵測": None}


class App:
    def __init__(self, root):
        self.root = root
        root.title("錄音 + GPU 語音轉文字")
        root.geometry("760x560")

        self.recording = False
        self.frames = []
        self.stream = None
        self.audio_q = queue.Queue()
        self.current_file = None
        self.model = None
        self.model_key = None
        self.model_lock = threading.Lock()
        self.start_time = None
        self.live_q = None  # 邊錄邊轉用的音訊佇列

        # ---- 上排：錄音控制 ----
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="麥克風：").pack(side="left")
        self.mic_var = tk.StringVar()
        self.mic_box = ttk.Combobox(top, textvariable=self.mic_var, width=38, state="readonly")
        self.mic_box.pack(side="left", padx=4)
        self._load_mics()

        self.rec_btn = ttk.Button(top, text="● 開始錄音", command=self.toggle_record)
        self.rec_btn.pack(side="left", padx=6)
        self.time_lbl = ttk.Label(top, text="00:00", font=("Consolas", 12))
        self.time_lbl.pack(side="left", padx=6)
        self.live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="邊錄邊轉文字", variable=self.live_var).pack(side="left", padx=6)

        # 音量條
        self.level = ttk.Progressbar(root, maximum=100)
        self.level.pack(fill="x", padx=8)

        # ---- 中排：轉文字設定 ----
        mid = ttk.Frame(root, padding=8)
        mid.pack(fill="x")

        ttk.Label(mid, text="模型：").pack(side="left")
        self.model_var = tk.StringVar(value=MODELS[0])
        ttk.Combobox(mid, textvariable=self.model_var, values=MODELS, width=14, state="readonly").pack(side="left")

        ttk.Label(mid, text="  語言：").pack(side="left")
        self.lang_var = tk.StringVar(value="中文")
        ttk.Combobox(mid, textvariable=self.lang_var, values=list(LANGS), width=8, state="readonly").pack(side="left")

        ttk.Label(mid, text="  裝置：").pack(side="left")
        self.dev_var = tk.StringVar(value="GPU (CUDA)")
        ttk.Combobox(mid, textvariable=self.dev_var, values=["GPU (CUDA)", "CPU"], width=10, state="readonly").pack(side="left")

        ttk.Button(mid, text="開啟音檔…", command=self.open_file).pack(side="right")
        self.tr_btn = ttk.Button(mid, text="轉文字", command=self.transcribe)
        self.tr_btn.pack(side="right", padx=6)

        self.file_lbl = ttk.Label(root, text="目前檔案：(無)", padding=(8, 0))
        self.file_lbl.pack(fill="x")

        # ---- 文字輸出 ----
        self.text = scrolledtext.ScrolledText(root, wrap="word", font=("Microsoft JhengHei", 11))
        self.text.pack(fill="both", expand=True, padx=8, pady=6)

        bottom = ttk.Frame(root, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        self.status = ttk.Label(bottom, text="就緒")
        self.status.pack(side="left")
        ttk.Button(bottom, text="儲存文字…", command=self.save_text).pack(side="right")
        ttk.Button(bottom, text="開啟錄音資料夾", command=lambda: os.startfile(REC_DIR)).pack(side="right", padx=6)

    # ---------------- 錄音 ----------------
    def _load_mics(self):
        self.mic_ids = []
        names = []
        try:
            default_in = sd.default.device[0]
            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"] > 0 and sd.query_hostapis(d["hostapi"])["name"] == "MME":
                    self.mic_ids.append(i)
                    names.append(d["name"])
        except Exception as e:
            names = [f"讀取失敗: {e}"]
            default_in = None
        self.mic_box["values"] = names
        if names:
            idx = self.mic_ids.index(default_in) if default_in in self.mic_ids else 0
            self.mic_box.current(idx)

    def toggle_record(self):
        if self.recording:
            self.stop_record()
        else:
            self.start_record()

    def start_record(self):
        if not self.mic_ids:
            messagebox.showerror("錯誤", "找不到麥克風")
            return
        dev = self.mic_ids[self.mic_box.current()]
        self.frames = []
        live_q = queue.Queue() if self.live_var.get() else None
        self.live_q = live_q

        def cb(indata, frames, t, status):
            chunk = indata.copy()
            self.audio_q.put(chunk)
            if live_q is not None:
                live_q.put(chunk)

        try:
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                         device=dev, callback=cb)
            self.stream.start()
        except Exception as e:
            messagebox.showerror("錄音失敗", str(e))
            return
        self.recording = True
        self.start_time = datetime.datetime.now()
        self.rec_btn.config(text="■ 停止錄音")
        self.status.config(text="錄音中…")
        if live_q is not None:
            self.text.delete("1.0", "end")
            self.tr_btn.config(state="disabled")
            threading.Thread(target=self._live_worker, args=(live_q,), daemon=True).start()
        self._poll()

    def _poll(self):
        while not self.audio_q.empty():
            chunk = self.audio_q.get()
            self.frames.append(chunk)
            peak = np.abs(chunk).max() / 32768 * 100
            self.level["value"] = min(100, peak * 1.5)
        if self.recording:
            sec = int((datetime.datetime.now() - self.start_time).total_seconds())
            self.time_lbl.config(text=f"{sec // 60:02d}:{sec % 60:02d}")
            self.root.after(50, self._poll)

    def stop_record(self):
        self.recording = False
        self.stream.stop()
        self.stream.close()
        self._poll()
        self.level["value"] = 0
        self.rec_btn.config(text="● 開始錄音")
        live_q, self.live_q = self.live_q, None
        if not self.frames:
            self.status.config(text="沒有錄到聲音")
            if live_q is not None:
                live_q.put(None)
            return
        data = np.concatenate(self.frames)
        name = datetime.datetime.now().strftime("rec_%Y%m%d_%H%M%S.wav")
        path = os.path.join(REC_DIR, name)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(data.tobytes())
        self._set_file(path)
        self.status.config(text=f"已儲存：{name}（{len(data) / SAMPLE_RATE:.1f} 秒）")
        if live_q is not None:
            # 告訴背景執行緒錄音結束，把剩下的音訊轉完並存 txt
            self.rec_btn.config(state="disabled")
            self.status.config(text=f"已儲存：{name}，正在轉最後一段…")
            live_q.put(("END", path))

    def _set_file(self, path):
        self.current_file = path
        self.file_lbl.config(text=f"目前檔案：{path}")

    def open_file(self):
        p = filedialog.askopenfilename(filetypes=[("音訊檔", "*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.webm"),
                                                  ("所有檔案", "*.*")])
        if p:
            self._set_file(p)

    # ---------------- 轉文字 ----------------
    def transcribe(self):
        if self.recording:
            messagebox.showinfo("提示", "請先停止錄音")
            return
        if not self.current_file:
            messagebox.showinfo("提示", "請先錄音或開啟音檔")
            return
        self.tr_btn.config(state="disabled")
        self.text.delete("1.0", "end")
        threading.Thread(target=self._transcribe_worker, daemon=True).start()

    def _ui(self, fn, *a, **kw):
        self.root.after(0, lambda: fn(*a, **kw))

    def _load_model(self, name, want_gpu):
        from faster_whisper import WhisperModel
        key = (name, want_gpu)
        if self.model_key == key:
            return self.model, self.model_device
        if want_gpu:
            try:
                self._ui(self.status.config, text=f"載入模型 {name} 到 GPU…（第一次會下載，請稍候）")
                m = WhisperModel(name, device="cuda", compute_type="float16")
                self.model, self.model_key, self.model_device = m, key, "GPU"
                return m, "GPU"
            except Exception as e:
                self._ui(self._append, f"[GPU 載入失敗，改用 CPU] {e}\n\n")
        self._ui(self.status.config, text=f"載入模型 {name} 到 CPU…")
        m = WhisperModel(name, device="cpu", compute_type="int8")
        self.model, self.model_key, self.model_device = m, key, "CPU"
        return m, "CPU"

    # ---------------- 邊錄邊轉 ----------------
    def _live_worker(self, live_q):
        """背景執行緒：累積音訊，在講話停頓處切段，一段一段丟給 Whisper。"""
        buf = np.zeros(0, dtype=np.int16)  # 還沒轉的音訊
        offset = 0.0                        # buf 開頭在整段錄音中的秒數
        lines, history = [], ""
        end_path, model, dev = None, None, "?"
        lang = LANGS[self.lang_var.get()]
        base_prompt = "以下是繁體中文的逐字稿。" if lang == "zh" else ""
        try:
            with self.model_lock:
                model, dev = self._load_model(self.model_var.get(), self.dev_var.get().startswith("GPU"))
            self._ui(self.status.config, text=f"錄音中…（邊錄邊轉，{dev}）")
            done = False
            while not done:
                # 把佇列裡的音訊收進 buf
                chunks = []
                try:
                    item = live_q.get(timeout=0.5)
                    while True:
                        if item is None:
                            done = True
                        elif isinstance(item, tuple):
                            end_path, done = item[1], True
                        else:
                            chunks.append(item[:, 0])
                        if done:
                            break
                        item = live_q.get_nowait()
                except queue.Empty:
                    pass
                if chunks:
                    buf = np.concatenate([buf] + chunks)

                cut = len(buf) if done else _find_cut(buf)
                if cut <= 0:
                    continue
                seg, buf = buf[:cut], buf[cut:]
                if len(seg) >= SAMPLE_RATE // 2:  # 太短（<0.5 秒）就不轉
                    prompt = (base_prompt + history[-60:]) or None
                    with self.model_lock:
                        segments, _ = model.transcribe(seg.astype(np.float32) / 32768, language=lang,
                                                       vad_filter=True, beam_size=5, initial_prompt=prompt)
                        for s in segments:
                            text = s.text.strip()
                            if not text:
                                continue
                            line = f"[{_fmt(offset + s.start)} → {_fmt(offset + s.end)}] {text}"
                            lines.append(line)
                            history += text
                            self._ui(self._append, line + "\n")
                offset += len(seg) / SAMPLE_RATE
                if not done:
                    self._ui(self.status.config, text=f"錄音中…（邊錄邊轉，{dev}，已轉到 {_fmt(offset)}）")

            if end_path:
                txt = os.path.splitext(end_path)[0] + ".txt"
                with open(txt, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
                self._ui(self.status.config, text=f"完成（{dev}），已存成 {os.path.basename(txt)}")
        except Exception as e:
            self._ui(messagebox.showerror, "邊錄邊轉失敗", str(e))
            self._ui(self.status.config, text="邊錄邊轉失敗（錄音檔仍有存好，可以按「轉文字」重轉）")
        finally:
            self._ui(self.rec_btn.config, state="normal")
            self._ui(self.tr_btn.config, state="normal")

    def _transcribe_worker(self):
        try:
            want_gpu = self.dev_var.get().startswith("GPU")
            with self.model_lock:
                self._transcribe_file(want_gpu)
        except Exception as e:
            self._ui(messagebox.showerror, "轉文字失敗", str(e))
            self._ui(self.status.config, text="轉文字失敗")
        finally:
            self._ui(self.tr_btn.config, state="normal")

    def _transcribe_file(self, want_gpu):
        model, dev = self._load_model(self.model_var.get(), want_gpu)
        lang = LANGS[self.lang_var.get()]
        prompt = "以下是繁體中文的逐字稿。" if lang == "zh" else None
        self._ui(self.status.config, text=f"轉文字中（{dev}）…")
        t0 = datetime.datetime.now()
        segments, info = model.transcribe(self.current_file, language=lang, vad_filter=True,
                                          beam_size=5, initial_prompt=prompt)
        lines = []
        for s in segments:
            line = f"[{_fmt(s.start)} → {_fmt(s.end)}] {s.text.strip()}"
            lines.append(line)
            self._ui(self._append, line + "\n")
        secs = (datetime.datetime.now() - t0).total_seconds()
        # 自動存一份 txt 在音檔旁邊
        txt = os.path.splitext(self.current_file)[0] + ".txt"
        try:
            with open(txt, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            saved = f"，已存成 {os.path.basename(txt)}"
        except OSError:
            saved = ""
        self._ui(self.status.config,
                 text=f"完成（{dev}，語言 {info.language}，耗時 {secs:.1f} 秒{saved}）")

    def _append(self, s):
        self.text.insert("end", s)
        self.text.see("end")

    def save_text(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("文字檔", "*.txt")])
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(self.text.get("1.0", "end"))
            self.status.config(text=f"已儲存 {p}")


def _find_cut(buf):
    """在講話停頓處找切點。音訊不到 8 秒就先不切；超過 25 秒強制切。回傳 0 代表先等等。"""
    n = len(buf)
    if n < 8 * SAMPLE_RATE:
        return 0
    win = SAMPLE_RATE * 3 // 100  # 30ms 一格
    start = 4 * SAMPLE_RATE       # 至少留 4 秒在前一段
    usable = (n - start) // win * win
    frames = buf[start:start + usable].astype(np.float32).reshape(-1, win)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    i = int(rms.argmin())
    quiet = rms[i] < 0.3 * np.median(rms) or rms[i] < 300
    if quiet or n >= 25 * SAMPLE_RATE:
        return start + i * win + win // 2
    return 0


def _fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
