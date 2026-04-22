#!/usr/bin/env python3
import subprocess
import sys
import os

def run_splash_screen():
    print("显示开屏界面...")
    result = subprocess.run(
        [sys.executable, "splash_screen.py"],
        cwd=os.path.dirname(__file__)
    )
    print("开屏界面显示完成。")

def run_camera_gui():
    print("启动摄像头采集程序(GUI)...")
    result = subprocess.run(
        [sys.executable, "camera_gui.py"],  # 改为调用新的GUI程序
        cwd=os.path.dirname(__file__)
    )
    if result.returncode != 0:
        print("摄像头采集程序运行失败！")
        sys.exit(result.returncode)
    print("摄像头采集完成。")

def run_stitch_gui():
    print("启动图像拼接GUI...")
    result = subprocess.run(
        [sys.executable, "stitch_gui.py"],
        cwd=os.path.dirname(__file__)
    )
    if result.returncode != 0:
        print("图像拼接GUI运行失败！")
        sys.exit(result.returncode)
    print("图像拼接完成。")

if __name__ == "__main__":
    run_splash_screen()  # 先显示开屏界面
    run_camera_gui()     # 然后启动摄像头GUI
    run_stitch_gui()     # 最后启动拼接GUI