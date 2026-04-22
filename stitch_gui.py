import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2 as cv
import numpy as np  # 添加 numpy 导入
from Stitch_detailed import (FEATURES_FIND_CHOICES, BLEND_CHOICES, 
                           WAVE_CORRECT_CHOICES, WARP_CHOICES, main)
import sys
import os

class StitchGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("图像拼接工具")
        
        # 设置为全屏模式
        self.root.attributes('-fullscreen', True)
        
        # 设置默认图像路径
        self.image_paths = [

        ]
        
        self.create_widgets()
        
    def create_widgets(self):
        # 配置根窗口的行和列权重
        self.root.grid_rowconfigure(0, weight=1)  # 主内容区
        self.root.grid_rowconfigure(1, weight=0)  # 状态栏
        self.root.grid_columnconfigure(0, weight=1)
        
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置主框架的行和列权重
        main_frame.grid_rowconfigure(1, weight=1)  # 图像列表行
        main_frame.grid_rowconfigure(2, weight=0)  # 预览按钮行
        main_frame.grid_rowconfigure(4, weight=1)  # 参数设置行
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        
        # 图像选择区域
        ttk.Label(main_frame, text="选择图像:", font=('SimHei', 16)).grid(row=0, column=0, sticky=tk.W, pady=5)
        self.image_list = tk.Listbox(main_frame, width=50, height=5, font=('SimHei', 14))
        self.image_list.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        # 添加滚动条
        scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=self.image_list.yview)
        scrollbar.grid(row=1, column=2, sticky=(tk.N, tk.S))
        self.image_list.config(yscrollcommand=scrollbar.set)
        
        # 自动填充默认图片路径
        for path in self.image_paths:
            self.image_list.insert(tk.END, path)
        
        # 按钮框架：添加图像、清除列表、预览图像
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # 增大按钮字体和宽度
        ttk.Button(button_frame, text="添加图像", command=self.add_images, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="清除列表", command=self.clear_images, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="预览图像", command=self.preview_images, width=20).pack(side=tk.LEFT, padx=5)
        
        # 参数设置区域
        param_frame = ttk.LabelFrame(main_frame, text="参数设置", padding="10")
        param_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        
        # 配置参数框架的网格
        for i in range(6):
            param_frame.grid_rowconfigure(i, weight=1)
        param_frame.grid_columnconfigure(0, weight=1)
        param_frame.grid_columnconfigure(1, weight=1)
        
        # 特征检测方法 
        ttk.Label(param_frame, text="特征检测:", font=('SimHei', 14)).grid(row=0, column=0, sticky=tk.W, pady=5)
        self.features_var = tk.StringVar(value='orb')         # 特征检测默认 orb
        features_combo = ttk.Combobox(param_frame, 
                                    textvariable=self.features_var,
                                    values=list(FEATURES_FIND_CHOICES.keys()),
                                    width=20, font=('SimHei', 12))
        features_combo.grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # 混合方式 
        ttk.Label(param_frame, text="混合方式:", font=('SimHei', 14)).grid(row=1, column=0, sticky=tk.W, pady=5)
        self.blend_var = tk.StringVar(value='multiband')      # 混合方式默认 multiband
        blend_combo = ttk.Combobox(param_frame, 
                                 textvariable=self.blend_var,
                                 values=BLEND_CHOICES,
                                 width=20, font=('SimHei', 12))
        blend_combo.grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # 波形校正
        ttk.Label(param_frame, text="波形校正:", font=('SimHei', 14)).grid(row=2, column=0, sticky=tk.W, pady=5)
        self.wave_var = tk.StringVar(value='horiz')           # 波形校正默认 horiz
        wave_combo = ttk.Combobox(param_frame, 
                                textvariable=self.wave_var,
                                values=list(WAVE_CORRECT_CHOICES.keys()),
                                width=20, font=('SimHei', 12))
        wave_combo.grid(row=2, column=1, sticky=tk.W, pady=5)
        
        # 分辨率设置
        ttk.Label(param_frame, text="配准分辨率:", font=('SimHei', 14)).grid(row=3, column=0, sticky=tk.W, pady=5)
        self.megapix_var = tk.StringVar(value='0.6')          # 分辨率默认 0.6
        ttk.Entry(param_frame, textvariable=self.megapix_var, width=20, font=('SimHei', 12)).grid(row=3, column=1, sticky=tk.W, pady=5)
        
        # 投影方式 
        ttk.Label(param_frame, text="投影方式:", font=('SimHei', 14)).grid(row=4, column=0, sticky=tk.W, pady=5)
        self.warp_var = tk.StringVar(value='spherical')       # 投影方式默认 spherical
        warp_combo = ttk.Combobox(param_frame, 
                                textvariable=self.warp_var,
                                values=WARP_CHOICES,
                                width=20, font=('SimHei', 12))
        warp_combo.grid(row=4, column=1, sticky=tk.W, pady=5)
        
        # CUDA加速和黑边裁剪选项
        option_frame = ttk.Frame(param_frame)
        option_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.cuda_var = tk.BooleanVar(value=False)            # CUDA默认关闭
        # 使用普通的tk.Checkbutton替代ttk.Checkbutton，因为它支持font选项
        tk.Checkbutton(option_frame, text="使用CUDA加速", 
                       variable=self.cuda_var, font=('SimHei', 12)).pack(side=tk.LEFT, padx=20)
        
        self.crop_var = tk.BooleanVar(value=True)             # 黑边裁剪默认启用
        # 使用普通的tk.Checkbutton替代ttk.Checkbutton
        tk.Checkbutton(option_frame, text="裁剪黑边", 
                       variable=self.crop_var, font=('SimHei', 12)).pack(side=tk.LEFT, padx=20)
        
        # 执行按钮和退出按钮
        btn_frame = ttk.Frame(main_frame)
        btn_frame.grid(row=5, column=0, columnspan=2, pady=15)
        
        # 增大按钮宽度和字体
        ttk.Button(btn_frame, text="开始拼接", 
                  command=self.start_stitch, width=25).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_frame, text="重启程序", 
                  command=self.restart_program, width=25).pack(side=tk.LEFT, padx=10)
        ttk.Button(btn_frame, text="退出程序", 
                  command=self.on_closing, width=25).pack(side=tk.LEFT, padx=10)
        
        # 状态栏 - 使用grid代替pack，并增大字体
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, font=('SimHei', 12))
        status_bar.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
    def add_images(self):
        files = filedialog.askopenfilenames(
            title="选择图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp")]
        )
        # 规范化路径
        for f in files:
            normalized_path = os.path.normpath(f)  # 规范化路径
            if (normalized_path not in self.image_paths):
                try:
                    # 验证图片是否可读
                    img = cv.imread(normalized_path)
                    if img is None:
                        messagebox.showerror("错误", f"无法读取图片: {normalized_path}")
                        continue
                    self.image_paths.append(normalized_path)
                    self.image_list.insert(tk.END, normalized_path)
                except Exception as e:
                    print(f"图片读取错误: {e}")
    
    def clear_images(self):
        self.image_paths.clear()
        self.image_list.delete(0, tk.END)
    
    def preview_images(self):
        # 获取选中的图像索引
        selected_indices = self.image_list.curselection()
        
        if not selected_indices:
            # 如果没有选择，预览所有图像
            self._show_preview_dialog(self.image_paths)
        else:
            # 预览选中的图像
            selected_paths = [self.image_list.get(i) for i in selected_indices]
            self._show_preview_dialog(selected_paths)
    
    def _show_preview_dialog(self, image_paths):
        # 创建预览对话框
        preview_window = tk.Toplevel(self.root)
        preview_window.title("图像预览")
        preview_window.geometry("1024x768")
        
        # 创建滚动条和画布
        canvas = tk.Canvas(preview_window)
        scrollbar_x = ttk.Scrollbar(preview_window, orient="horizontal", command=canvas.xview)
        scrollbar_y = ttk.Scrollbar(preview_window, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=scrollbar_x.set, yscrollcommand=scrollbar_y.set)
        
        # 布局滚动条和画布
        scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 创建内容框架
        content_frame = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=content_frame, anchor=tk.NW)
        
        # 最大预览宽度（为了适应屏幕）
        max_width = 900
        
        # 显示每个图像
        for i, image_path in enumerate(image_paths):
            try:
                # 读取图像
                img = cv.imread(image_path)
                if img is None:
                    ttk.Label(content_frame, text=f"无法加载图像: {os.path.basename(image_path)}", 
                             font=('SimHei', 12)).grid(row=i, column=0, pady=10, sticky=tk.W)
                    continue
                
                # 调整图像大小以适应预览窗口
                h, w = img.shape[:2]
                scale = min(max_width / w, 0.6)  # 最大宽度900，高度不超过屏幕的60%
                new_w = int(w * scale)
                new_h = int(h * scale)
                img_resized = cv.resize(img, (new_w, new_h))
                
                # 转换颜色空间（OpenCV: BGR -> Tkinter: RGB）
                img_rgb = cv.cvtColor(img_resized, cv.COLOR_BGR2RGB)
                
                # 转换为Tkinter可用的格式
                img_tk = self._cv2_to_tkinter(img_rgb)
                
                # 显示图像和文件名
                ttk.Label(content_frame, text=f"图像 {i+1}: {os.path.basename(image_path)}", 
                         font=('SimHei', 12)).grid(row=i*2, column=0, pady=5, sticky=tk.W)
                tk.Label(content_frame, image=img_tk).grid(row=i*2+1, column=0, pady=5)
                
                # 保存图像引用防止被垃圾回收
                setattr(content_frame, f"img_ref_{i}", img_tk)
            except Exception as e:
                ttk.Label(content_frame, text=f"预览图像出错: {str(e)}", 
                         font=('SimHei', 12)).grid(row=i, column=0, pady=10, sticky=tk.W)
        
        # 添加关闭按钮
        ttk.Button(content_frame, text="关闭预览", command=preview_window.destroy, 
                  width=20).grid(row=len(image_paths)*2, column=0, pady=20)
        
        # 更新画布滚动区域
        content_frame.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))
        
    def _cv2_to_tkinter(self, cv_img):
        # 将OpenCV图像转换为Tkinter PhotoImage
        height, width = cv_img.shape[:2]
        
        # 计算RGB值并转换为PhotoImage
        photo = tk.PhotoImage(width=width, height=height)
        
        # 提取RGB值并设置到PhotoImage中
        for y in range(height):
            for x in range(width):
                r, g, b = cv_img[y, x]
                photo.put(f"#{r:02x}{g:02x}{b:02x}", (x, y))
        
        return photo
    
    def start_stitch(self):
        if len(self.image_paths) < 2:
            messagebox.showerror("错误", "至少需要两张图片")
            return
            
        try:
            # 构建命令行参数
            sys.argv = [
                'stitch_gui.py',
                *self.image_paths,
                '--features', self.features_var.get(),
                '--blend', self.blend_var.get(),
                '--wave_correct', self.wave_var.get(),
                '--warp', self.warp_var.get(),
                '--work_megapix', str(float(self.megapix_var.get())),
                '--try_cuda', str(bool(self.cuda_var.get())),
                # 新增裁剪参数
                '--no_crop_black' if not self.crop_var.get() else ''
            ]
            
            # 移除空参数
            sys.argv = [arg for arg in sys.argv if arg != '']
            
            self.status_var.set("正在拼接...")
            self.root.update()
            
            import numpy as np
            main()
            
            self.status_var.set("拼接完成")
            messagebox.showinfo("完成", "图像拼接已完成")
            
        except ValueError as e:
            self.status_var.set("参数错误")
            messagebox.showerror("错误", f"参数格式不正确: {str(e)}")
        except Exception as e:
            self.status_var.set("拼接失败，准备重启...")
            messagebox.showerror("错误", f"拼接失败: {str(e)}\n程序将重启")
            # 拼接失败后自动重启程序
            self.restart_program()

    def restart_program(self):
        # 关闭当前窗口
        self.root.destroy()
        
        # 重启整个程序（从main.py开始）
        try:
            # 获取当前Python解释器路径
            python = sys.executable
            # 获取main.py的路径
            main_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main.py')
            # 启动新的进程运行main.py
            os.execl(python, python, main_py)
        except Exception as e:
            print(f"重启程序失败: {e}")
    
    def on_closing(self):
        # 销毁窗口
        self.root.destroy()
        
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = StitchGUI()
    app.run()