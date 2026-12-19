# 2026_auto_team8_choijaeyong
8조 oreo o's
팀장 최재용
팀원 박성현,김지환,박민석,박형빈

## 프로젝트 소개
F1TENTH 1/10 스케일 차량으로 바닥 테이프 차선 구간과 장애물·통로 구간을 자율주행으로 통과하는 프로젝트입니다.
카메라로 차선이 인식되는 동안에는 카메라로 주행하고, 차선이 끊긴 뒤 LiDAR로 통로 입구가 확인되면 LiDAR 주행으로 전환합니다.

### 하드웨어
- 차량 플랫폼: F1TENTH (휠베이스 0.324 m)
- 연산: NVIDIA Jetson Nano
- LiDAR: YDLIDAR TES (시야각 270°)
- 카메라: FLIR 카메라 (1920×1200)
- 구동: 3300KV BLDC 모터, VESC 모터 컨트롤러
- 소프트웨어: ROS 2 (rclpy), PyTorch, Transformers, OpenCV

### 시스템 구성
```
 /flir_camera/image_raw ─▶ [camera_follower]  ─▶ /hybrid/camera_drive ─┐
                                 │ /lane/path                           │
 /scan, /odom ───────────▶ [lidar_follower]   ─▶ /hybrid/lidar_drive  ─┼▶ [drive_arbiter] ─▶ /drive ─▶ VESC
                                 │ /waypoint_line                       │
                                 └──────────────────────────────────────┘
```

| 노드 | 파일 | 역할 |
|---|---|---|
| camera_follower | camera_lane_node.py | SegFormer로 테이프 차선 인식, Pure Pursuit 조향 |
| lidar_follower | reactive_node_cjy.py | LiDAR 기반 회피 경로 생성 및 추종 |
| drive_arbiter | camera_lidar_arbiter.py | 카메라/LiDAR 명령 중 하나를 선택해 /drive로 발행 |

## 구현 알고리즘

### 1. 카메라 차선 추종 (camera_lane_node.py)
1. 차선 분할: 직접 학습한 SegFormer 모델로 영상에서 테이프 영역을 분할합니다. (임계값 0.55)
2. 조감도 변환: 바닥 기준점 4개로 구한 호모그래피로 마스크를 뒤차축 기준 좌표(2 cm 격자)로 변환합니다.
3. 차선 중심 경로 추정
   - 전방 거리별로 차선 폭에 맞는 좌우 테이프 쌍을 찾아 중앙선을 계산합니다.
   - 코너에서 한쪽 테이프만 보이면 테이프를 세선화해 추적하고, 차선 폭의 절반만큼 안쪽으로 옮겨 중앙선을 만듭니다.
   - 직전 프레임의 중앙선을 참고해 보이는 테이프가 왼쪽인지 오른쪽인지 판단합니다.
4. 지연 보상 Pure Pursuit: 영상 처리 시간 동안 차가 이동한 거리를 odom으로 보정한 뒤 목표점을 정합니다. 곡률이 큰 코너에서는 조향 이득을 최대 1.2배까지 높입니다.
5. 속도: 앞쪽 경로의 최대 곡률 κ로 v = √(a_lat / κ)를 계산해 감속합니다. (a_lat = 0.6 m/s², 최저 0.75 m/s)
6. 안전: 조향 변화율 1 rad/s 제한, 유효 경로 3프레임 연속 인식 시 출발, 0.55 s 동안 경로가 없으면 정지합니다.

### 2. LiDAR 반응형 주행 (reactive_node_cjy.py)
1. 전처리: 무효 측정값을 최대 거리로 바꾸고 이웃 빔 최소값 필터를 적용합니다. 거리가 급변하는 경계 뒤쪽에는 가상 장애물 점을 추가해 가려진 영역을 빈 공간으로 보지 않도록 했습니다.
2. DP 경로 계획: 전방 0.35~2.35 m를 11개 구간으로 나누고, 구간마다 횡방향 후보(±2.4 m, 2.5 cm 간격)를 두어 전체 점수가 가장 높은 경로를 동적 계획법(Viterbi)으로 구합니다.
   - 점수 요소: 장애물과의 여유 거리(최소 0.32 m, 목표 0.55 m), 경로 기울기에 따른 차체 점유 폭, 횡이동량
   - 좌우 공간을 비교해 넓은 쪽에 가산점을 주고, 반대 방향 판단이 3프레임 연속일 때만 방향을 바꿔 좌우 흔들림을 줄였습니다.
3. 조향: 뒤차축 기준 Pure Pursuit에 언더스티어 보정을 더했습니다.
   - 룩어헤드 L1 = 0.60 + 0.35·v (전방이 막히거나 통로가 좁으면 짧게 조정)
   - δ = atan(L·κ) + K_us·κ·v²
   - 차체 옆 간격이 좁으면 반대쪽으로 반발 조향을 더하고, 좁은 쪽으로는 조향하지 않습니다. LiDAR가 보지 못하는 차체 뒤쪽 옆은 최근 0.8 s 동안의 스캔 점을 odom으로 옮겨 기억해 사용합니다.
   - 정면이 막힌 90° 코너에서는 트인 쪽으로 최대 조향하는 급회전 동작을 사용합니다.
4. 속도: 조향각과 전방 거리로 기본 속도를 정한 뒤, 아래 제한값 중 가장 작은 값을 적용합니다.
   - 그립 한계 √(a_lat/κ), 곡률 사전 감속, 제동거리 √(2·a·d), 경로 여유, 차체 옆 간격, 코너 진입 감속
   - 가속 3 m/s², 감속 8 m/s²로 변화율을 제한합니다.
5. 안전: 정면 0.25 m 이내 장애물, 0.3 s 이상 스캔 끊김, 유효 측정 25% 미만일 때 정지하고, 종료 시 정지 명령을 3회 보냅니다.

### 3. 주행 모드 선택 (camera_lidar_arbiter.py)
- 모드는 wait, camera, lidar 세 가지이며 카메라를 우선합니다.
- camera 모드: 카메라 경로가 3회 연속 안정적으로 나오면 진입합니다.
- camera에서 lidar로 전환: 카메라 경로가 끊긴 상태에서 다음 조건을 모두 만족할 때 전환합니다.
  - LiDAR 점 군집 두 개 사이에 차폭 + 16 cm 이상의 입구가 있음 (여러 조각으로 나뉜 파이프 면도 각도별로 맞춰 탐지)
  - LiDAR 계획 경로가 입구 안쪽을 통과함
  - 조향 경로와 계획 경로 위에 장애물이 없음
- /drive에 다른 발행 노드가 없을 때만 명령을 내보내 명령 충돌을 막고, 가속을 3 m/s²로 제한합니다.



# 코드 실행방법--> 4개창 열어서 ssh 연결후 명령어 각각 실행


# 카메라
source /opt/ros/humble/setup.bash

ros2 launch spinnaker_camera_driver driver_node.launch.py \
camera_type:=blackfly_s serial:="'25320905'"




# 라이더
source ~/ydlidar_ws/install/setup.bash
ros2 launch ydlidar_ros2_driver ydlidar_launch.py



# bringup
source ~/f1tenth_ws/install/setup.bash
ros2 launch f1tenth_stack bringup_launch.py



# 실행
ros2 launch ~/f1tenth_models/camera_lidar.launch.py drive:=true



# 자유주제
- 정지명령과 서행 명령 수행
- 빨간색 정지 표지판 감지 즉시 3초 정지후 재출발
- 파란색 서행 표지판 감지시 속도 서행하며 주행

# 터미널 1 — 기존 주행 명령 생성
ros2 launch ~/f1tenth_models/camera_lidar.launch.py drive:=false

# 터미널 2
~/f1tenth_data/.mobilesam-venv/bin/python \
  ~/f1tenth_models/sign_speed_node.py \
  --model ~/yolo11n_sign_final.pt \
  --stop-class stop_sign \
  --height-ratio 0.05 \
  --drive


  




