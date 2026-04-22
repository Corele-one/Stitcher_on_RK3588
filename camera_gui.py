import cv2
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import time
import os
import sys

class CameraGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("双摄像头拍摄系统")
        
        # 设置为全屏模式
        self.root.attributes('-fullscreen', True)
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 配置摄像头参数
        self.cameras = [
            {'cam_id': 22, 'name': 'CSI-3', 'state': 'idle', 'latest_frame': None, 'preview_thread': None, 'capture_thread': None, 'cap': None},
            {'cam_id': 31, 'name': 'CSI-1', 'state': 'idle', 'latest_frame': None, 'preview_thread': None, 'capture_thread': None, 'cap': None}
        ]
        
        # 创建锁用于线程安全
        self.lock = threading.Lock()
        
        # 创建主框架
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建左右两个摄像头预览的框架
        self.cam_frames = []
        for i, cam in enumerate(self.cameras):
            cam_frame = ttk.LabelFrame(self.main_frame, text=cam['name'], padding="10")
            cam_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
            self.cam_frames.append(cam_frame)
            
            # 创建预览标签
            preview_label = tk.Label(cam_frame)
            preview_label.pack(fill=tk.BOTH, expand=True)
            cam['preview_label'] = preview_label
            
            # 创建按钮框架
            btn_frame = ttk.Frame(cam_frame, padding="5")
            btn_frame.pack(fill=tk.X)
            
            # 创建预览按钮
            preview_btn = ttk.Button(btn_frame, text="开始预览", command=lambda idx=i: self.toggle_preview(idx))
            preview_btn.pack(side=tk.LEFT, padx=5)
            cam['preview_btn'] = preview_btn
            
            # 创建拍摄按钮
            capture_btn = ttk.Button(btn_frame, text="拍摄", command=lambda idx=i: self.capture_image(idx), state=tk.DISABLED)
            capture_btn.pack(side=tk.LEFT, padx=5)
            cam['capture_btn'] = capture_btn
        
        # 创建退出按钮
        exit_frame = ttk.Frame(self.root, padding="5")
        exit_frame.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Button(exit_frame, text="退出程序", command=self.on_closing, width=20).pack(side=tk.RIGHT, padx=10, pady=10)
        
        # 创建底部状态条
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(exit_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=10)
        
        # 检查两个摄像头是否都已拍摄
        self.captured_count = 0
        
    def toggle_preview(self, idx):
        cam = self.cameras[idx]
        
        if cam['state'] == 'idle':
            # 打开摄像头
            try:
                cam['cap'] = cv2.VideoCapture(cam['cam_id'])
                if not cam['cap'].isOpened():
                    messagebox.showerror("错误", f"{cam['name']} 打开失败")
                    return
                
                cam['state'] = 'previewing'
                cam['preview_btn']['text'] = "停止预览"
                cam['capture_btn']['state'] = tk.NORMAL
                self.status_var.set(f"{cam['name']} 开始预览")
                
                # 启动预览线程
                cam['preview_thread'] = threading.Thread(target=self.preview_loop, args=(idx,))
                cam['preview_thread'].daemon = True
                cam['preview_thread'].start()
            except Exception as e:
                messagebox.showerror("错误", f"打开摄像头时出错: {str(e)}")
                if cam['cap']:
                    cam['cap'].release()
        else:
            # 停止预览
            with self.lock:
                cam['state'] = 'idle'
            
            if cam['cap']:
                cam['cap'].release()
                cam['cap'] = None
            
            cam['preview_btn']['text'] = "开始预览"
            cam['capture_btn']['state'] = tk.DISABLED
            self.status_var.set(f"{cam['name']} 停止预览")
            
            # 清空预览标签
            cam['preview_label'].config(image='')
            cam['latest_frame'] = None
    
    def preview_loop(self, idx):
        cam = self.cameras[idx]
        
        while cam['state'] == 'previewing':
            ret, frame = cam['cap'].read()
            if ret:
                # 旋转图像
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
                # 获取屏幕尺寸
                screen_width = self.root.winfo_screenwidth()
                screen_height = self.root.winfo_screenheight()
                
                # 转换为RGB格式
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 调整大小以适应屏幕（两个摄像头平分宽度）
                new_width = int(screen_width / 2 * 0.9)  # 每个摄像头占屏幕宽度的45%
                height, width = rgb_frame.shape[:2]
                new_height = int(height * (new_width / width))
                
                # 确保高度不超过屏幕高度
                if new_height > screen_height * 0.8:
                    new_height = int(screen_height * 0.8)
                    new_width = int(width * (new_height / height))
                
                resized_frame = cv2.resize(rgb_frame, (new_width, new_height))
                
                # 转换为Tkinter可用的格式
                img = Image.fromarray(resized_frame)
                imgtk = ImageTk.PhotoImage(image=img)
                
                # 保存最新帧用于拍摄
                with self.lock:
                    cam['latest_frame'] = frame.copy()
                
                # 更新预览
                cam['preview_label'].imgtk = imgtk
                cam['preview_label'].config(image=imgtk)
                
            # 短暂休眠以降低CPU使用率
            time.sleep(0.05)
    
    def capture_image(self, idx):
        cam = self.cameras[idx]
        
        if cam['state'] == 'previewing' and cam['latest_frame'] is not None:
            # 保存图像
            image_path = f"/home/linaro/Desktop/{cam['name']}.jpg"
            try:
                cv2.imwrite(image_path, cam['latest_frame'])
                self.status_var.set(f"{cam['name']} 已保存至 {image_path}")
                cam['preview_btn']['text'] = "开始预览"
                cam['capture_btn']['state'] = tk.DISABLED
                
                # 增加已拍摄计数
                with self.lock:
                    self.captured_count += 1
                    
                    # 检查是否两个摄像头都已拍摄
                    if self.captured_count == len(self.cameras):
                        self.status_var.set("所有图像已拍摄完成，准备进行拼接...")
                        # 延迟一小段时间确保文件已保存
                        self.root.after(1000, self.on_closing)
            except Exception as e:
                messagebox.showerror("错误", f"保存图像时出错: {str(e)}")
    
    def on_closing(self):
        # 释放所有摄像头资源
        for cam in self.cameras:
            if cam['cap']:
                cam['cap'].release()
        
        # 销毁窗口
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = CameraGUI(root)
    root.mainloop()