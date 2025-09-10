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
from vpython import box, vector, color, rate, canvas

class UnityDataServer:
    def __init__(self, host="0.0.0.0", port=8082, data_file="unity_data_log.jsonl"):
        self.app = FastAPI()
        self.host = host
        self.port = port
        self.data_file = data_file
        self.msg_buffer = RingBuffer(size=1024, fps=60)
        self.transforms = RealWorldTransforms()
        self.scene = canvas(title="Robot Frame Visualization", width=800, height=600)
        self.box_left = box(pos=vector(0,0,0), length=0.4, height=0.2, width=0.1, color=color.red)
        self.box_right = box(pos=vector(0,0,0), length=0.4, height=0.2, width=0.1, color=color.cyan)
        self._register_routes()

    def visualize_box(self, left_robot, right_robot):
        # left_robot/right_robot: (x, y, z, qw, qx, qy, qz)
        def quat_to_axis_up(quat):
            from scipy.spatial.transform import Rotation as R
            r = R.from_quat(quat)
            rot_matrix = r.as_matrix()
            axis = vector(*rot_matrix[:,0])
            up = vector(*rot_matrix[:,1])
            return axis, up
        lx, ly, lz = left_robot[:3]
        lquat = left_robot[3:]
        rx, ry, rz = right_robot[:3]
        rquat = right_robot[3:]
        self.box_left.pos = vector(lx, ly, lz)
        self.box_right.pos = vector(rx, ry, rz)
        self.box_left.axis, self.box_left.up = quat_to_axis_up(lquat)
        self.box_right.axis, self.box_right.up = quat_to_axis_up(rquat)

    def _register_routes(self):
        @self.app.post("/unity")
        async def collect_unity_data(request: Request):
            data = await request.json()
            data["_timestamp"] = datetime.now().isoformat()
            # 保存到文件
            with open(self.data_file, "a") as f:
                f.write(json.dumps(data) + "\n")
            # 数据模型校验和缓存
            try:
                mes = UnityMes.model_validate(data)
                self.msg_buffer.push(mes)
                # 坐标变换（左右手）
                left_raw = np.array(mes.leftHand.wristPos + mes.leftHand.wristQuat)
                right_raw = np.array(mes.rightHand.wristPos + mes.rightHand.wristQuat)
                left_robot = self.transforms.unity2robot_frame(left_raw, left=True)
                right_robot = self.transforms.unity2robot_frame(right_raw, left=False)
                # print("左手机器人坐标:", left_robot)
                # print("右手机器人坐标:", right_robot)
                self.visualize_box(left_robot, right_robot)
            except Exception as e:
                print("数据解析或变换错误:", e)
            return {"status": "ok"}

    def start(self):
        uvicorn.run(self.app, host=self.host, port=self.port)

# 直接运行时启动 server
if __name__ == "__main__":
    server = UnityDataServer()
    server.start()