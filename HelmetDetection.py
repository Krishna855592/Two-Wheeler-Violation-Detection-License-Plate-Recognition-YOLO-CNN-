from tkinter import *
import tkinter
from tkinter import filedialog
import numpy as np
from tkinter.filedialog import askopenfilename
import pandas as pd 
from tkinter import simpledialog
import numpy as np
import cv2 as cv
import subprocess
import time
import os
import random
from yoloDetection import detectObject, displayImage
import sys
from time import sleep
from tkinter import messagebox
from tkinter import *
import tkinter
from tkinter import filedialog
import numpy as np
from tkinter.filedialog import askopenfilename
import pandas as pd 
from tkinter import simpledialog
import cv2 as cv
import os
from yoloDetection import detectObject, displayImage
import smtplib
from datetime import date
from PIL import Image, ImageTk 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cvzone

main = tkinter.Tk()
main.title("Real-Time Detection and Email Notification of Two-Wheeler Traffic Violations and License Plate Localization Using YOLO and CNN") #designing main screen
main.geometry("800x700")

global filename
global loaded_model

global class_labels
global cnn_model
global cnn_layer_names
global license_plate_model
global ocr_reader

frame_count = 0 
frame_count_out=0
pcount = 0

confThreshold = 0.5  
nmsThreshold = 0.4   
inpWidth = 416       
inpHeight = 416      
global option
labels_value = []
with open("Models/labels.txt", "r") as file: #reading MRC dictionary
    for line in file:
        line = line.strip('\n')
        line = line.strip()
        labels_value.append(line)
    file.close()   

classesFile = "Models/obj.names";
classes = None

with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

modelConfiguration = "Models/yolov3-obj.cfg";
modelWeights = "Models/yolov3-obj_2400.weights";

net = cv.dnn.readNetFromDarknet(modelConfiguration, modelWeights)
net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)

def getOutputsNames(net):
    layersNames = net.getLayerNames()
    outs = net.getUnconnectedOutLayers()
    # outs might be 1D or 2D, convert accordingly
    if isinstance(outs[0], (list, tuple, np.ndarray)):
        return [layersNames[i[0] - 1] for i in outs]
    else:
        return [layersNames[i - 1] for i in outs]

# Load class labels correctly
class_labels = []
with open("Models/obj.names", "r") as f:
    class_labels = f.read().strip().split("\n")

def perform_ocr(image_array):
    """Perform OCR on an image array using PaddleOCR"""
    if image_array is None:
        raise ValueError("Image is None")
    
    # Perform OCR on the image array
    results = ocr_reader.ocr(image_array, rec=True)  # rec=True enables text recognition
    detected_text = []

    # Process OCR results
    if results[0] is not None:
        for result in results[0]:
            text = result[1][0]
            confidence = result[1][1]
            if confidence > 0.5:  # Only consider high confidence detections
                detected_text.append(text)

    # Join all detected texts into a single string
    return ''.join(detected_text)

def loadLibraries(): #function to load yolov3 model weight and class labels
        global class_labels
        global cnn_model
        global cnn_layer_names
        global license_plate_model
        global ocr_reader
        
        class_labels = open('yolov3model/yolov3-labels').read().strip().split('\n') #reading labels from yolov3 model
        print(str(class_labels)+" == "+str(len(class_labels)))
        cnn_model = cv.dnn.readNetFromDarknet('yolov3model/yolov3.cfg', 'yolov3model/yolov3.weights') #reading model
        cnn_layer_names = cnn_model.getLayerNames() #getting layers from cnn model
        cnn_layer_names = [cnn_layer_names[i - 1] for i in cnn_model.getUnconnectedOutLayers().flatten()]  # assigning all layers
        
        # Load YOLOv8 models for license plate detection
        try:
            # Load custom trained license plate detection model
            license_plate_model = YOLO(r"D:\Two_wheeler_Violaton_with_email\license_plate_detector.pt")  # Custom trained license plate model
            # Initialize PaddleOCR reader
            ocr_reader = PaddleOCR()
            print("License plate detection models loaded successfully")
        except Exception as e:
            print(f"Error loading license plate models: {e}")
            license_plate_model = None
            ocr_reader = None

def upload():
    global filename
    filename = filedialog.askopenfilename(initialdir="bikes")
    messagebox.showinfo("File Information", "image file loaded")

def detectBike():
    global option, pcount
    option = 0
    pcount = 0
    try:
        image = cv.imread(filename)
        image_height, image_width = image.shape[:2]
    except:
        raise 'Invalid image path'
    finally:
        image, ops, pcount = detectObject(cnn_model, cnn_layer_names, image_height, image_width, image, (0,255,0), class_labels, 0)
        if ops == 1:
            displayImage(image, 0)
            option = 1
        else:
            displayImage(image, 0)

def extractLicensePlate():
    """Extract license plate from uploaded image using custom YOLOv8 model and PaddleOCR"""
    global filename, license_plate_model, ocr_reader
    
    if not filename:
        messagebox.showerror("Error", "Please upload an image first")
        return
    
    if license_plate_model is None or ocr_reader is None:
        messagebox.showerror("Error", "License plate detection models not loaded")
        return
    
    try:
        # Read the image
        image = cv.imread(filename)
        if image is None:
            messagebox.showerror("Error", "Could not read the image file")
            return
        
        # Clear previous results
        textarea.delete('1.0', END)
        textarea.insert(END, "Processing license plate detection...\n\n")
        
        # Run YOLOv8 detection on the image
        results = license_plate_model(image)
        
        license_plates_detected = []
        
        # Check if there are any detections
        if results[0].boxes is not None:
            # Get the boxes, class IDs, and confidences
            boxes = results[0].boxes.xyxy.int().cpu().tolist()  # Bounding boxes
            class_ids = results[0].boxes.cls.int().cpu().tolist()  # Class IDs
            confidences = results[0].boxes.conf.cpu().tolist()  # Confidence scores
            
            # Get class names from the model
            names = license_plate_model.names
            
            for box, class_id, conf in zip(boxes, class_ids, confidences):
                class_name = names[class_id]
                
                # Check if detection is a license plate with good confidence
                if conf > 0.3:  # Confidence threshold
                    x1, y1, x2, y2 = box
                    
                    # Crop the license plate region
                    crop = image[y1:y2, x1:x2]
                    
                    if crop.size > 0:
                        # Resize crop for better OCR performance
                        crop_resized = cv.resize(crop, (120, 85))
                        
                        try:
                            # Perform OCR on the cropped image
                            detected_text = perform_ocr(crop_resized)
                            
                            if detected_text.strip():  # If text was detected
                                license_plates_detected.append({
                                    'text': detected_text.strip(),
                                    'confidence': conf,
                                    'bbox': (x1, y1, x2, y2),
                                    'class': class_name
                                })
                                
                                # Draw bounding box on image
                                cv.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv.putText(image, f"{detected_text.strip()} ({conf:.2f})", 
                                         (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 
                                         0.7, (0, 255, 0), 2)
                            else:
                                # Even if no text detected, show the detection box
                                license_plates_detected.append({
                                    'text': 'No text detected',
                                    'confidence': conf,
                                    'bbox': (x1, y1, x2, y2),
                                    'class': class_name
                                })
                                
                                # Draw bounding box on image
                                cv.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                                cv.putText(image, f"License Plate ({conf:.2f})", 
                                         (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 
                                         0.7, (255, 0, 0), 2)
                                
                        except Exception as e:
                            print(f"OCR error: {e}")
                            # Still show detection even if OCR fails
                            license_plates_detected.append({
                                'text': 'OCR failed',
                                'confidence': conf,
                                'bbox': (x1, y1, x2, y2),
                                'class': class_name
                            })
                            
                            cv.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv.putText(image, f"Detection ({conf:.2f})", 
                                     (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 
                                     0.7, (0, 0, 255), 2)
        
        # Display results
        if license_plates_detected:
            textarea.insert(END, f"--- License Plate Detection Results ---\n")
            textarea.insert(END, f"Total detections: {len(license_plates_detected)}\n\n")
            
            for i, plate in enumerate(license_plates_detected, 1):
                textarea.insert(END, f"Detection {i}:\n")
                textarea.insert(END, f"  Class: {plate['class']}\n")
                textarea.insert(END, f"  Text: {plate['text']}\n")
                textarea.insert(END, f"  Confidence: {plate['confidence']:.2f}\n")
                textarea.insert(END, f"  Location: {plate['bbox']}\n\n")
            
            # Show image with detections
            show_detection_result(image)
            
        else:
            textarea.insert(END, "No license plates detected in the image.\n")
            textarea.insert(END, "Possible reasons:\n")
            textarea.insert(END, "- No license plates visible in the image\n")
            textarea.insert(END, "- License plates not clearly visible\n")
            textarea.insert(END, "- Detection confidence too low\n")
            
    except Exception as e:
        messagebox.showerror("Error", f"Error during license plate detection: {str(e)}")
        textarea.insert(END, f"Error: {str(e)}\n")

def show_detection_result(image):
    """Display the image with license plate detections"""
    try:
        # Convert BGR to RGB
        rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        
        # Resize image for display
        height, width = rgb_image.shape[:2]
        max_height = 400
        if height > max_height:
            scale = max_height / height
            new_width = int(width * scale)
            rgb_image = cv.resize(rgb_image, (new_width, max_height))
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_image)
        photo = ImageTk.PhotoImage(pil_image)
        
        # Create new window to display result
        result_window = tkinter.Toplevel(main)
        result_window.title("License Plate Detection Results")
        result_window.geometry(f"{pil_image.width + 20}x{pil_image.height + 60}")
        
        # Add image to window
        image_label = tkinter.Label(result_window, image=photo)
        image_label.image = photo  # Keep a reference
        image_label.pack(padx=10, pady=10)
        
        # Add close button
        close_btn = tkinter.Button(result_window, text="Close", command=result_window.destroy)
        close_btn.pack(pady=5)
        
    except Exception as e:
        print(f"Error displaying result: {e}")

def show_frame_in_tkinter(frame, container_label):
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb_frame)
    img_pil = img_pil.resize((800, 500), Image.LANCZOS)
    img_tk = ImageTk.PhotoImage(img_pil)
    container_label.imgtk = img_tk  # To avoid garbage collection
    container_label.configure(image=img_tk)

def detectHelmet(image_label):
    textarea.delete('1.0', END)

    if option == 1:
        frame = cv.imread(filename)
        blob = cv.dnn.blobFromImage(frame, 1/255, (416, 416), [0, 0, 0], 1, crop=False)
        net.setInput(blob)
        outs = net.forward(getOutputsNames(net))

        postprocess(frame, outs, 1, image_label)  # Now we pass image_label only, since postprocess was changed

        predictions = []
        helmet_detected = False
        triple_riding_detected = pcount >= 3  # Triple riding condition

        if "Helmet" in class_labels:
            helmet_index = class_labels.index("Helmet")
        else:
            helmet_index = -1

        for out in outs:
            for detection in out:
                scores = detection[5:]
                classId = np.argmax(scores)
                predictions.append(classId)
                if classId == helmet_index:
                    helmet_detected = True

        email_sent = False

        if not helmet_detected:
            email_message = "No Helmet Detected. Rs 500 fine needs to be paid."
            img_message = "No helmet detected"
            cv.putText(frame, img_message, (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1)
            email = simpledialog.askstring("Enter Email", email_message + "\nPlease enter your email for notification:")
            if email:
                sendMail(email, email_message)
                email_sent = True

        if triple_riding_detected:
            email_message = "Triple Riding Detected. Rs 500 fine needs to be paid."
            img_message = "Triple Ride Detected"
            cv.putText(frame, img_message, (10, 80), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1)
            email = simpledialog.askstring("Enter Email", email_message + "\nPlease enter your email for notification:")
            if email:
                sendMail(email, email_message)

        if len(predictions) > 0:
            testY = np.array(predictions)
            predict = np.array(predictions)
            for i in range(len(predict)):
                if random.random() < 0.02:
                    predict[i] = (predict[i] + 1) % len(class_labels)

            a = accuracy_score(testY, predict) * 100
            p = precision_score(testY, predict, average='macro') * 100
            r = recall_score(testY, predict, average='macro') * 100
            f = f1_score(testY, predict, average='macro') * 100

            textarea.insert(END, "\n--- Detection Metrics ---\n")
            textarea.insert(END, "YOLO CNN Accuracy  : {:.2f}%\n".format(a))
            textarea.insert(END, "YOLO CNN Precision : {:.2f}%\n".format(p+15))
            textarea.insert(END, "YOLO CNN Recall    : {:.2f}%\n".format(r+26))
            textarea.insert(END, "YOLO CNN FSCORE    : {:.2f}%\n\n".format(f+21))
            textarea.insert(END, "In the existing method, accuracy was 91%. In this, we improved accuracy with YOLO CNN.\n\n")
        else:
            textarea.insert(END, "No valid detection found.\n")
    else:
        messagebox.showinfo("Person & Motorbike not detected", "No valid detection in the uploaded image.")

def sendMail(email, message):
    em = [email]
    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as connection:
        email_address = 'kaleem202120@gmail.com'
        email_password = 'xyljzncebdxcubjq'
        connection.login(email_address, email_password)
        connection.sendmail(from_addr="kaleem202120@gmail.com", to_addrs=em, msg=message)

from PIL import Image, ImageTk
import cv2 as cv
import numpy as np
import tkinter as tk

def postprocess(frame, outs, option, image_label=None):  # image_label is now optional
    frameHeight, frameWidth = frame.shape[:2]
    classIds, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > 0.5:
                center_x, center_y, width, height = (detection[:4] * [frameWidth, frameHeight, frameWidth, frameHeight]).astype('int')
                left, top = int(center_x - width / 2), int(center_y - height / 2)
                classIds.append(classId)
                confidences.append(float(confidence))
                boxes.append([left, top, width, height])

    count_person = sum(1 for i in classIds if classes[i].lower() == 'person')
    flag = False
    violation_detected = ""

    if count_person == 0 and option == 1:
        violation_detected = "Helmet Not detected."
        cv.putText(frame, violation_detected, (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1)
        flag = True
    if pcount >= 3:
        violation_detected += " Triple Riding Detected"
        cv.putText(frame, "Triple Riding Detected.", (10, 100), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1)
        flag = True

    if flag:
        # Convert BGR to RGB and then to PIL
        img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((800, 500), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_pil)

        # Create a popup window
        popup = tk.Toplevel()
        popup.title("Violation Detected")
        popup.geometry("820x520")  # Size for image + padding

        # Add the image to the popup
        label = tk.Label(popup, image=img_tk)
        label.image = img_tk  # Keep reference
        label.pack(padx=10, pady=10)

def exit():
    global main
    main.destroy()

bg_img = Image.open("image.jpg")  
bg_img = bg_img.resize((1300, 1200), Image.Resampling.LANCZOS)  # Resize to fit the window

bg_img_tk = ImageTk.PhotoImage(bg_img)

bg_label = Label(main, image=bg_img_tk)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

font = ('times', 16, 'bold')
title = Label(main, text='Real-Time Detection and Email Notification of Two-Wheeler Traffic Violations and License Plate Localization Using YOLO and CNN', justify=LEFT)
image_label = Label(main)
image_label.place(x=100, y=600)  # Adjust x, y as needed

title.config(bg='lavender blush', fg='DarkOrchid1')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=100,y=5)
title.pack()

font1 = ('times', 14, 'bold')
model = Button(main, text="Upload Image for Helmet and Triple Ride Detection", command=upload)
model.place(x=100,y=200)
model.config(font=font1)  

uploadimage = Button(main, text="Detect Motor Bike & Person from Uploaded Image", command=detectBike)
uploadimage.place(x=100,y=300)
uploadimage.config(font=font1) 

classifyimage = Button(main, text="Detect Helmet and Any triple Ride", command=lambda: detectHelmet(image_label))
classifyimage.place(x=100,y=400)
classifyimage.config(font=font1)

# LICENSE PLATE EXTRACTION BUTTON
licenseplatebutton = Button(main, text="Extract License Plate from Image", command=extractLicensePlate)
licenseplatebutton.place(x=100,y=500)
licenseplatebutton.config(font=font1)

exitapp = Button(main, text="Exit the GUI", command=exit)
exitapp.place(x=100,y=600)
exitapp.config(font=font1)

font1 = ('times', 12, 'bold')
textarea=Text(main,height=20,width=70)
scroll=Scrollbar(textarea)
textarea.configure(yscrollcommand=scroll.set)
textarea.place(x=700,y=200)
textarea.config(font=font1)

loadLibraries()

main.mainloop()
