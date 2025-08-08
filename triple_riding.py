import cv2 as cv
import numpy as np

def detect_triple_riding_from_file(filename, net, classes):
    frame = cv.imread(filename)
    frameHeight, frameWidth = frame.shape[:2]

    # Prepare input blob and run forward pass
    blob = cv.dnn.blobFromImage(frame, 1/255, (416, 416), [0,0,0], 1, crop=False)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())

    # Parse YOLO outputs
    boxes = []
    classIds = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > 0.5:
                center_x, center_y, width, height = (detection[:4] * [frameWidth, frameHeight, frameWidth, frameHeight]).astype('int')
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                boxes.append([left, top, int(width), int(height)])
                classIds.append(classId)

    # Find motorbikes and persons
    motorbikes = [boxes[i] for i, cid in enumerate(classIds) if classes[cid].lower() == 'motorbike']
    persons = [boxes[i] for i, cid in enumerate(classIds) if classes[cid].lower() == 'person']

    triple_riding_detected = False
    for mb_box in motorbikes:
        count = 0
        for p_box in persons:
            if boxes_overlap(mb_box, p_box):
                count += 1
        if count >= 3:
            triple_riding_detected = True
            left, top, w, h = mb_box
            cv.rectangle(frame, (left, top), (left + w, top + h), (0, 0, 255), 3)
            cv.putText(frame, "Triple Riding Detected", (left, top - 10), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    return frame, triple_riding_detected

def boxes_overlap(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    return xA < xB and yA < yB
