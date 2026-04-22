import cv2, threading, queue, time, subprocess,os

# 移除与硬件按键相关的常量和配置
CFG = [
    {'cam_id': 22, 'name': 'CSI-3'},
    {'cam_id': 31, 'name': 'CSI-1'}
]

class CamState:
    IDLE, PREVIEWING, CAPTURE = range(3)

    def __init__(self, cfg):
        self.cfg  = cfg
        self.state = self.IDLE
        self.latest = None
        self.cap = cv2.VideoCapture(cfg['cam_id'])
        if not self.cap.isOpened():
            raise RuntimeError(f"{cfg['name']} 打开失败")
        self.lock = threading.Lock()

        # 移除硬件按键监听线程，只保留取帧线程
        threading.Thread(target=self._grab_loop, daemon=True).start()

    

    # ---------- 持续取帧 ----------
    def _grab_loop(self):
        while True:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.latest = frame.copy()
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.latest

    # ---------- 主线程调用 ----------
    def handle_main(self):
        with self.lock:
            if self.state == self.PREVIEWING and self.latest is not None:
                cv2.imshow(f"Preview-{self.cfg['name']}", self.latest)
                return True
            elif self.state == self.CAPTURE and self.latest is not None:
                img = cv2.rotate(self.latest, cv2.ROTATE_90_COUNTERCLOCKWISE)
                cv2.imwrite(f"/home/linaro/Desktop/{self.cfg['name']}.jpg", img)
                print(f"[{self.cfg['name']}] 已保存 /home/linaro/Desktop/{self.cfg['name']}.jpg")
                self.state = self.IDLE        # 回到 IDLE
                cv2.destroyWindow(f"Preview-{self.cfg['name']}")
                return False  # 窗口已销毁
        return False

# 创建两路摄像头
cams = [CamState(c) for c in CFG]

# ---------- 主循环 ----------
while True:
    any_preview = False
    for cam in cams:
        if cam.handle_main():
            any_preview = True
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if not any_preview:
        time.sleep(0.05)          # 省电

# ---------- 退出 ----------
cv2.destroyAllWindows()
for cam in cams:
    cam.cap.release()

# 等待两张照片都保存好再拼
left  = "/home/linaro/Desktop/CSI-1.jpg"
right = "/home/linaro/Desktop/CSI-3.jpg"

# 可选：阻塞等到文件落地（最多等 10 s）
for p in (left, right):
    for _ in range(100):          # 100*0.1 s = 10 s
        if os.path.exists(p):
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f"超时未检测到照片 {p}")