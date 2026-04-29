from argoverse.map_representation.map_api import ArgoverseMap

# 初始化 ArgoverseMap
avm = ArgoverseMap()

import numpy as np
import pandas as pd

# 假设你有一个城市名称和区域范围
city_name = "PIT"  # 城市名称，例如 "PIT" 或 "MIA"
query_area = np.array([[x_min, y_min], [x_max, y_max]])  # 查询区域的边界

# 获取查询区域内的车道
lane_ids = avm.get_lane_ids_in_xy_bbox(query_area[0][0], query_area[0][1], query_area[1][0], query_area[1][1], city_name)

# 打印车道 ID
print("Lane IDs in the area:", lane_ids)

# 获取每条车道的详细信息
for lane_id in lane_ids:
    lane_obj = avm.get_lane_segment(lane_id)
    print(f"Lane ID: {lane_id}")
    print(f"Centerline: {lane_obj.centerline}")
    print(f"Left boundary: {lane_obj.left_lane_boundary}")
    print(f"Right boundary: {lane_obj.right_lane_boundary}")
    print(f"Turn direction: {lane_obj.turn_direction}")
    print(f"Lane type: {lane_obj.lane_type}")
    print(f"Is intersection: {lane_obj.is_intersection}")
    print("-" * 50)

import matplotlib.pyplot as plt

# 绘制车道
for lane_id in lane_ids:
    lane_obj = avm.get_lane_segment(lane_id)
    centerline = np.array(lane_obj.centerline)
    left_boundary = np.array(lane_obj.left_lane_boundary)
    right_boundary = np.array(lane_obj.right_lane_boundary)

    plt.plot(centerline[:, 0], centerline[:, 1], 'b-', label="Centerline")
    plt.plot(left_boundary[:, 0], left_boundary[:, 1], 'r--', label="Left Boundary")
    plt.plot(right_boundary[:, 0], right_boundary[:, 1], 'g--', label="Right Boundary")

plt.legend()
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Lane Visualization")
plt.show()