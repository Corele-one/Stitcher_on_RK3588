import tkinter as tk
from tkinter import ttk
import time
import os

class SplashScreen:
    def __init__(self, root):
        self.root = root
        self.root.title("图像拼接系统")
        
        # 设置为全屏模式
        self.root.attributes('-fullscreen', True)
        self.root.config(bg="black")
        
        # 创建内容框架
        content_frame = ttk.Frame(root)
        content_frame.place(relx=0.5, rely=0.5, anchor="center")
        
        # 添加标题
        title_label = ttk.Label(
            content_frame, 
            text="图像拼接系统", 
            font=("SimHei", 48, "bold"),
            foreground="white",
            background="black"
        )
        title_label.pack(pady=20)
        
        # 添加副标题
        subtitle_label = ttk.Label(
            content_frame, 
            text="双摄像头采集与图像拼接", 
            font=("SimHei", 24),
            foreground="white",
            background="black"
        )
        subtitle_label.pack(pady=10)
        
        # 添加进度条
        self.progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(
            content_frame, 
            variable=self.progress_var, 
            length=400, 
            mode="determinate"
        )
        progress_bar.pack(pady=30)
        
        # 开始加载动画
        self.update_progress()
        
    def update_progress(self):
        # 更新进度条
        current_progress = self.progress_var.get()
        if current_progress < 100:
            self.progress_var.set(current_progress + 5)
            self.root.after(100, self.update_progress)
        else:
            # 进度完成后延迟关闭
            self.root.after(500, self.root.destroy)

if __name__ == "__main__":
    splash_root = tk.Tk()
    app = SplashScreen(splash_root)
    splash_root.mainloop()