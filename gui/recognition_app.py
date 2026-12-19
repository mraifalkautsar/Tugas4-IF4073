"""Tkinter application for images, video files, and YOLO webcam inference."""

import argparse
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic, perf_counter
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from threadpoolctl import threadpool_limits

from src.recognition.classical import ClassicalRecognizer
from src.recognition.drawing import draw_detections
from src.recognition.yolo import YoloRecognizer
from src.utils.dataset import read_image

GESTURE_TITLE = "Gestur batu, gunting, kertas"
CLASSICAL_TITLE = "Metode klasik"
TASK_NAMES = {
    GESTURE_TITLE: "rock-paper-scissors",
    "Kartu remi": "playing-cards",
}
METHODS = {CLASSICAL_TITLE: "classical", "YOLO": "yolo"}
BACKGROUND = "#101821"
PANEL = "#152231"
BORDER = "#293b4d"
TEXT = "#edf5fa"
MUTED = "#9fb2c2"
ACCENT = "#93e7ac"


@dataclass
class InferenceView:
    image: np.ndarray
    label: str
    milliseconds: float
    stage: str


class Preview(tk.Canvas):
    """Keep an image fitted inside a resizable display without distorting it."""

    def __init__(self, parent, placeholder: str):
        super().__init__(
            parent,
            background=PANEL,
            highlightthickness=1,
            highlightbackground=BORDER,
            width=450,
            height=350,
        )
        self.source = None
        self.photo = None
        self.placeholder = placeholder
        self.bind("<Configure>", self.render)

    def show(self, image=None, *, placeholder: str | None = None) -> None:
        self.source = None
        if image is not None:
            color = cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB
            self.source = Image.fromarray(cv2.cvtColor(image, color))
        if placeholder is not None:
            self.placeholder = placeholder
        self.render()

    def render(self, _event=None) -> None:
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if self.source is None:
            self.create_text(
                width / 2, height / 2, text=self.placeholder, fill=MUTED, font=("Helvetica", 11)
            )
            return
        if width <= 16 or height <= 16:
            return
        thumbnail = ImageOps.contain(
            self.source,
            (width - 16, height - 16),
            Image.Resampling.BILINEAR,
        )
        self.photo = ImageTk.PhotoImage(thumbnail)
        self.create_image(width / 2, height / 2, image=self.photo)


class RecognitionApp:
    def __init__(self, root: tk.Tk, device: str, camera: int):
        self.root = root
        self.device = device
        self.camera = camera
        self.image = None
        self.models = {}
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.stop_signal = Event()
        self.frames = SimpleQueue()
        self.streaming = False
        self.task = tk.StringVar(value=GESTURE_TITLE)
        self.method = tk.StringVar(value=CLASSICAL_TITLE)
        self.status = tk.StringVar(value="Buka citra untuk memulai")
        self.source_name = tk.StringVar(value="Belum ada masukan")
        self.result = tk.StringVar(value="—")
        self.timing = tk.StringVar(value="—")
        self.right_title = tk.StringVar(value="Hasil pemrosesan klasik")
        self.mode_controls = []
        self._build()
        self._set_busy(False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self) -> None:
        root = self.root
        root.title("Pengenalan Objek · IF4073")
        root.geometry("1110x735")
        root.minsize(1000, 565)
        root.configure(bg=BACKGROUND)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            "TButton",
            font=("Helvetica", 10),
            padding=(12, 8),
            background=PANEL,
            foreground=TEXT,
            bordercolor=BORDER,
        )
        style.map("TButton", background=[("active", BORDER)], foreground=[("disabled", "#647488")])
        style.configure(
            "Accent.TButton",
            background=ACCENT,
            foreground=BACKGROUND,
            font=("Helvetica", 10, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#b2f5c5"), ("disabled", BORDER)],
            foreground=[("disabled", MUTED)],
        )
        style.configure(
            "TCombobox",
            padding=6,
            fieldbackground=PANEL,
            background=PANEL,
            foreground=TEXT,
            arrowcolor=ACCENT,
        )
        style.map(
            "TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)]
        )
        root.option_add("*TCombobox*Listbox.background", PANEL)
        root.option_add("*TCombobox*Listbox.foreground", TEXT)

        content = tk.Frame(root, bg=BACKGROUND, padx=28, pady=20)
        content.pack(fill="both", expand=True)
        content.columnconfigure((0, 1), weight=1, uniform="previews")
        content.rowconfigure(3, weight=1)

        heading = tk.Frame(content, background=BACKGROUND)
        heading.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 18))
        self._label(
            heading, text="IF4073  /  PEMROSESAN CITRA DIGITAL", color=ACCENT, size=9, bold=True
        ).pack(anchor="w")
        self._label(heading, text="Pengenalan Objek", size=26, bold=True).pack(
            anchor="w", pady=(3, 0)
        )

        toolbar = tk.Frame(content, background=BACKGROUND)
        toolbar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 15))
        self._combobox(toolbar, "Permasalahan", self.task, TASK_NAMES, 27)
        self._combobox(toolbar, "Metode", self.method, METHODS, 16)
        actions = tk.Frame(toolbar, background=BACKGROUND)
        actions.pack(side="right", anchor="s")
        self.open_button = ttk.Button(actions, text="Buka citra", command=self.open_image)
        self.run_button = ttk.Button(
            actions, text="Kenali", style="Accent.TButton", command=self.run_image
        )
        self.video_button = ttk.Button(actions, text="Buka video", command=self.open_video)
        self.camera_button = ttk.Button(actions, text="Webcam", command=self.open_webcam)
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop_stream)
        for button in (
            self.open_button,
            self.run_button,
            self.video_button,
            self.camera_button,
            self.stop_button,
        ):
            button.pack(side="left", padx=(6, 0))

        self._label(content, textvariable=self.source_name, size=10, color=MUTED).grid(
            row=2,
            column=0,
            sticky="w",
            pady=(0, 5),
        )
        self._label(content, textvariable=self.right_title, size=10, color=MUTED).grid(
            row=2,
            column=1,
            sticky="w",
            padx=(8, 0),
            pady=(0, 5),
        )
        self.original = Preview(content, "Pilih citra, video, atau webcam")
        self.processed = Preview(content, "Hasil akan tampil di sini")
        self.original.grid(row=3, column=0, sticky="nsew", padx=(0, 8))
        self.processed.grid(row=3, column=1, sticky="nsew", padx=(8, 0))

        footer = tk.Frame(
            content, bg=PANEL, padx=16, pady=9, highlightbackground=BORDER, highlightthickness=1
        )
        footer.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        self._label(footer, text="Prediksi", color=MUTED, background=PANEL, size=9).pack(
            side="left"
        )
        self._label(
            footer, textvariable=self.result, color=ACCENT, background=PANEL, size=16, bold=True
        ).pack(side="left", padx=(12, 24))
        self._label(footer, textvariable=self.timing, background=PANEL, size=11).pack(side="right")
        self._label(footer, text="Waktu pemrosesan", color=MUTED, background=PANEL, size=9).pack(
            side="right", padx=10
        )
        self._label(content, textvariable=self.status, color=MUTED, size=9).grid(
            row=5,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(8, 0),
        )

    @staticmethod
    def _label(parent, *, color=TEXT, background=BACKGROUND, size=10, bold=False, **kwargs):
        font = ("Helvetica", size, "bold" if bold else "normal")
        return tk.Label(parent, fg=color, bg=background, font=font, **kwargs)

    def _combobox(self, parent, title, selection, options, width):
        group = tk.Frame(parent, background=BACKGROUND)
        group.pack(side="left", padx=(0, 14))
        self._label(group, text=title, color=MUTED, size=9).pack(anchor="w", pady=(0, 3))
        control = ttk.Combobox(
            group, values=list(options), textvariable=selection, width=width, state="readonly"
        )
        control.pack()
        control.bind("<<ComboboxSelected>>", self.change_selection)
        self.mode_controls.append(control)

    def change_selection(self, _event=None) -> None:
        self.right_title.set(
            "Deteksi YOLO" if self.method.get() == "YOLO" else "Hasil pemrosesan klasik"
        )
        self.processed.show(placeholder="Jalankan pengenalan untuk pilihan ini")
        self.result.set("—")
        self.timing.set("—")
        if self.image is None:
            self.original.show(placeholder="Pilih citra, video, atau webcam")
            self.source_name.set("Belum ada masukan")
            self.status.set("Buka citra atau pilih YOLO untuk video dan webcam")
        else:
            self.status.set("Klik Kenali untuk memperbarui hasil")
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        for control in self.mode_controls:
            control.configure(state="disabled" if busy else "readonly")
        self.open_button.configure(state="disabled" if busy else "normal")
        self.run_button.configure(
            state="normal" if not busy and self.image is not None else "disabled"
        )
        streams_enabled = not busy and self.method.get() == "YOLO"
        self.video_button.configure(state="normal" if streams_enabled else "disabled")
        self.camera_button.configure(state="normal" if streams_enabled else "disabled")
        self.stop_button.configure(state="normal" if self.streaming else "disabled")

    def _model(self, task: str, method: str):
        key = (task, method)
        if key not in self.models:
            if method == "classical":
                self.models[key] = ClassicalRecognizer(task)
            else:
                self.models[key] = YoloRecognizer(task, self.device)
        return self.models[key]

    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[
                ("Citra", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("Semua file", "*"),
            ]
        )
        if path:
            self.load_image(Path(path))

    def load_image(self, path: Path) -> None:
        try:
            image = read_image(path)
        except (OSError, ValueError, cv2.error) as error:
            self.status.set(str(error))
            return
        self.image = image
        filename = path.name
        if len(filename) > 48:
            filename = f"…{filename[-47:]}"
        self.source_name.set(filename)
        self.original.show(image)
        self.change_selection()
        self.status.set("Citra siap. Pilih metode lalu klik Kenali.")

    def run_image(self) -> None:
        if self.image is None:
            return
        task = TASK_NAMES[self.task.get()]
        method = METHODS[self.method.get()]
        self._set_busy(True)
        self.processed.show(placeholder="Memproses citra…")
        self.result.set("—")
        self.timing.set("—")
        self.status.set("Memproses citra…")
        self.future = self.executor.submit(self._infer, self.image, task, method)
        self.root.after(25, self._poll_image)

    def _infer(self, image: np.ndarray, task: str, method: str) -> InferenceView:
        model = self._model(task, method)
        with threadpool_limits(limits=2):
            start = perf_counter()
            result = model.predict(image)
            milliseconds = (perf_counter() - start) * 1000
        if method == "yolo":
            label = "Gagal deteksi"
            if result:
                best = result[0]
                label = f"{best.label} · {best.confidence:.1%}"
            preview = draw_detections(image, result)
            stage = f"{len(result)} deteksi"
        else:
            label = result.label or "Gagal mengenali kartu"
            preview = result.intermediate
            if task == "rock-paper-scissors":
                stage = "Kontras lokal (CLAHE) dan masker warna"
            elif result.box is not None:
                stage = "Koreksi perspektif"
            else:
                stage = "Masker segmentasi"

        return InferenceView(preview, label, milliseconds, stage)

    def _poll_image(self) -> None:
        if not self.future.done():
            self.root.after(25, self._poll_image)
            return
        try:
            view = self.future.result()
            self.processed.show(view.image)
            self.result.set(view.label)
            self.timing.set(f"{view.milliseconds:.1f} ms")
            if self.method.get() == "YOLO":
                self.right_title.set("Deteksi YOLO")
                self.status.set(view.stage)
            else:
                self.right_title.set(view.stage)
                self.status.set("Pengenalan selesai")
        except Exception as error:
            self.processed.show(placeholder="Pengenalan gagal")
            self.status.set(str(error))
        self._set_busy(False)

    def open_video(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Semua file", "*")]
        )
        if path:
            self.start_stream(path)

    def open_webcam(self) -> None:
        self.start_stream(self.camera)

    def start_stream(self, source: int | str) -> None:
        self.streaming = True
        self.stop_signal.clear()
        self.image = None
        self.frames = SimpleQueue()
        if isinstance(source, int):
            self.source_name.set(f"Webcam {source}")
        else:
            self.source_name.set(Path(source).name)
        self.status.set("Membuka sumber video…")
        self.original.show(placeholder="Memuat cuplikan…")
        self.processed.show(placeholder="Menyiapkan YOLO…")
        self.result.set("—")
        self.timing.set("—")
        self._set_busy(True)
        self.future = self.executor.submit(self._stream, source, TASK_NAMES[self.task.get()])
        self.root.after(25, self._poll_stream)

    def _stream(self, source: int | str, task: str) -> None:
        capture = cv2.VideoCapture(source)
        try:
            if not capture.isOpened():
                raise OSError(f"Gagal membuka sumber video: {source}")
            from_webcam = isinstance(source, int)
            delay = 0.0
            if from_webcam:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                fps = capture.get(cv2.CAP_PROP_FPS)
                if fps > 0:
                    delay = 1 / fps
            while not self.stop_signal.is_set():
                start = monotonic()
                okay, frame = capture.read()
                if not okay:
                    if from_webcam and not self.stop_signal.is_set():
                        raise OSError("Webcam berhenti mengirim gambar")
                    break
                result = self._infer(frame, task, "yolo")
                # Drop any frame the GUI has not displayed yet.
                try:
                    self.frames.get_nowait()
                except Empty:
                    pass
                self.frames.put((frame, result))
                elapsed = monotonic() - start
                self.stop_signal.wait(max(0, delay - elapsed))
        finally:
            capture.release()

    def _poll_stream(self) -> None:
        try:
            frame, view = self.frames.get_nowait()
        except Empty:
            pass
        else:
            self.original.show(frame)
            self.processed.show(view.image)
            self.result.set(view.label)
            self.timing.set(f"{view.milliseconds:.1f} ms")
            self.status.set(view.stage)
        if not self.future.done() or not self.frames.empty():
            self.root.after(25, self._poll_stream)
            return
        try:
            self.future.result()
            self.status.set("Pemutaran berhenti" if self.stop_signal.is_set() else "Video selesai")
        except Exception as error:
            self.original.show(placeholder="Periksa kamera atau berkas video")
            self.processed.show(placeholder="Sumber video tidak tersedia")
            self.status.set(str(error))
        self.streaming = False
        self._set_busy(False)

    def stop_stream(self) -> None:
        self.stop_signal.set()
        self.stop_button.configure(state="disabled")

    def close(self) -> None:
        self.stop_signal.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, mps, or a CUDA index such as 0")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--task", choices=TASK_NAMES.values())
    parser.add_argument("--method", choices=METHODS.values())
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    root = tk.Tk()
    app = RecognitionApp(root, args.device, args.camera)
    if args.task:
        for title, task in TASK_NAMES.items():
            if task == args.task:
                app.task.set(title)
                break
    if args.method:
        for title, method in METHODS.items():
            if method == args.method:
                app.method.set(title)
                break
    app.change_selection()
    if args.image:
        app.load_image(args.image)
        if app.image is not None:
            root.after(100, app.run_image)
    root.mainloop()


if __name__ == "__main__":
    main()
