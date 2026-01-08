import cv2
import numpy as np
from ultralytics import YOLO
import cvzone

def in_polygon(result,in_left,in_right,in_top,in_bottom):
    return in_left > 0 or in_right > 0 or in_top > 0 or in_bottom > 0

# def RGB(event, x, y, flags, param):
#     if event == cv2.EVENT_MOUSEMOVE:
#         point = [x, y]
#         print(point)

# cv2.namedWindow('RGB')
# cv2.setMouseCallback('RGB', RGB)
# Load COCO class names



# Load the YOLOv8 model
model = YOLO("runs/obb/train26/weights/best.pt")
names=model.names
# Open the video file (use video file or webcam, here using webcam)
cap = cv2.VideoCapture('output_videos/undistorted_video_Thu_2017.mp4')
out = cv2.VideoWriter('output.avi',cv2.VideoWriter_fourcc('M','J','P','G'), 60, (640,640))
# count=0
# ret,first_frame = cap.read()
# first_frame = cv2.resize(first_frame, (640,640))
# cv2.imshow('RGB', first_frame)
# cv2.waitKey(0)
left = [(191,259),(223,459),(84,465),(52,333)]
right = [(402,207),(532,171),(596,256),(488,351)]
top = [(214,232),(195,131),(287,101),(349,173)]
bottom = [(445,407),(454,537),(331,596),(263,471)]

# Wider boxes 
# left = [(157,262),(226,486),(108,468),(70,312)]
# right = [(418,175),(545,142),(608,258),(503,357)]
# top = [(182,215),(173,126),(306,96),(366,152)]
# bottom = [(479,400),(512,598),(307,625),(226,488)]
while cap.isOpened():
    ret, frame = cap.read()

    frame = cv2.resize(frame, (640,640))
    # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inference = model.track(frame,conf=0.5,iou=0.35)
    boxes = inference[0].obb.xyxy.int().cpu().tolist()
    class_ids = inference[0].obb.cls.int().cpu().tolist()
    confidences = inference[0].obb.conf.cpu().tolist()
    for box, class_id, conf in zip(boxes, class_ids, confidences):
        c = names[class_id]
        x1, y1, x2, y2 = box
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        in_left = cv2.pointPolygonTest(np.array(left,np.int32),(cx,cy),False)
        in_right = cv2.pointPolygonTest(np.array(right,np.int32),(cx,cy),False)
        in_top = cv2.pointPolygonTest(np.array(top,np.int32),(cx,cy),False)
        in_bottom = cv2.pointPolygonTest(np.array(bottom,np.int32),(cx,cy),False)
        if in_polygon(c,in_left,in_right,in_top,in_bottom):
            cv2.circle(frame,(cx,cy),4,(0,0,255),-1)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cvzone.putTextRect(frame,f'{c}',(x1,y1),1,1)
    cv2.polylines(frame, [np.array(left,np.int32)], True, (0, 255, 0), 2)
    cv2.polylines(frame, [np.array(right,np.int32)], True, (0, 255, 0), 2)
    cv2.polylines(frame, [np.array(top,np.int32)], True, (0, 255, 0), 2)
    cv2.polylines(frame, [np.array(bottom,np.int32)], True, (0, 255, 0), 2)
    cv2.imshow('RGB', frame)
    out.write(frame)
    cv2.waitKey(1)
    
# # Release the video capture object and close the display window
out.release()
cap.release()
cv2.destroyAllWindows()
