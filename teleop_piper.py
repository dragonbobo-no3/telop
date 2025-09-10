from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import os
import json
from datetime import datetime
from utils.ring_buffer import RingBuffer
from utils.data_models import UnityMes
from utils.real_world_transforms import RealWorldTransforms
import numpy as np
import matplotlib.pyplot as plt

class UnityDataServer:
    def __init__(self, host="0.0.0.0", port=8082, data_file="unity_data_log.jsonl"):
        self.app = FastAPI()
        self.host = host
        self.port = port
        self.data_file = data_file
        self.msg_buffer = RingBuffer(size=1024, fps=60)
        self.transforms = RealWorldTransforms()
        self._register_routes()

    def _register_routes(self):
        @self.app.post("/unity")
        async def collect_unity_data(request: Request):
            data = await request.json()
            data["_timestamp"] = datetime.now().isoformat()
            try:
                mes = UnityMes.model_validate(data)
                self.msg_buffer.push(mes)
                # 交换左右手数据
                left_raw = np.array(mes.rightHand.wristPos + mes.rightHand.wristQuat)
                right_raw = np.array(mes.leftHand.wristPos + mes.leftHand.wristQuat)
                left_robot = self.transforms.unity2robot_frame(left_raw, left=True)
                right_robot = self.transforms.unity2robot_frame(right_raw, left=False)
                save_data = {
                    "_timestamp": data["_timestamp"],
                    "left": left_robot.tolist(),
                    "right": right_robot.tolist()
                }
                with open(self.data_file, "a") as f:
                    f.write(json.dumps(save_data) + "\n")
            except Exception as e:
                print("数据解析或变换错误:", e)
            return {"status": "ok"}

    def plot_data(self):
        # 读取数据文件，绘制每一维随时间变化曲线
        left_data = []
        right_data = []
        timestamps = []
        with open(self.data_file, "r") as f:
            for line in f:
                item = json.loads(line)
                timestamps.append(item["_timestamp"])
                left_data.append(item["left"])
                right_data.append(item["right"])
        left_data = np.array(left_data)
        right_data = np.array(right_data)
        dims = ["x", "y", "z", "roll", "pitch", "yaw"]
        plt.figure(figsize=(12, 8))
        for i in range(6):
            plt.subplot(2, 3, i+1)
            plt.plot(left_data[:, i], label="left")
            plt.plot(right_data[:, i], label="right")
            plt.title(dims[i])
            plt.legend()
        plt.tight_layout()
        plt.show()

    def start(self):
        uvicorn.run(self.app, host=self.host, port=self.port)

# 直接运行时启动 server
if __name__ == "__main__":
    server = UnityDataServer()
    # server.start()
    server.plot_data()