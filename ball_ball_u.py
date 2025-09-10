from vpython import box, vector, color, rate, canvas
import threading
import json
from fastapi import FastAPI, Request
import uvicorn
import numpy as np
from scipy.spatial.transform import Rotation as R

app = FastAPI()
left_pos = vector(0, 0, 0)
right_pos = vector(0, 0, 0)
left_axis = vector(1, 0, 0)
left_up = vector(0, 1, 0)
right_axis = vector(1, 0, 0)
right_up = vector(0, 1, 0)

def quat_to_axis_up(quat):
    # quat: [w, x, y, z] or [x, y, z, w] (Unity通常是[x, y, z, w])
    # VPython默认 axis=(1,0,0), up=(0,1,0)
    # 这里假设Unity是[x, y, z, w]
    r = R.from_quat(quat)
    rot_matrix = r.as_matrix()
    axis = vector(*rot_matrix[:,0])  # x轴
    up = vector(*rot_matrix[:,1])    # y轴
    return axis, up

@app.post("/unity")
async def unity(request: Request):
    global left_pos, right_pos, left_axis, left_up, right_axis, right_up
    data = await request.json()
    try:
        lx, ly, lz = data["leftHand"]["wristPos"]
        lquat = data["leftHand"]["wristQuat"]  # [x, y, z, w]
        rx, ry, rz = data["rightHand"]["wristPos"]
        rquat = data["rightHand"]["wristQuat"]
        left_pos = vector(lx * 2, ly * 2, lz * 6)
        right_pos = vector(rx * 2, ry * 2, rz * 6)
        left_axis, left_up = quat_to_axis_up(lquat)
        right_axis, right_up = quat_to_axis_up(rquat)
    except Exception as e:
        print("Parse error:", e)
    return {"status": "ok"}

def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8082)

threading.Thread(target=run_server, daemon=True).start()

scene = canvas(title="3D Box Control", width=800, height=600)
box_left = box(pos=left_pos, length=0.4, height=0.2, width=0.1, color=color.red, axis=left_axis, up=left_up)
box_right = box(pos=right_pos, length=0.4, height=0.2, width=0.1, color=color.cyan, axis=right_axis, up=right_up)

while True:
    rate(60)
    box_left.pos = left_pos
    box_left.axis = left_axis
    box_left.up = left_up
    box_right.pos = right_pos
    box_right.axis = right_axis
    box_right.up = right_up