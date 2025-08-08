import string
import easyocr
import cv2
import numpy as np

# Initialize the OCR reader
ocr_reader = easyocr.Reader(['en'], gpu=False)

def read_license_plate(license_plate_crop):
    """
    Read the license plate text from the given cropped image.
    
    Args:
        license_plate_crop (PIL.Image.Image or numpy array): Cropped image of the license plate.
        
    Returns:
        tuple: Tuple containing the formatted license plate text and its confidence score.
    """
    
    detections = ocr_reader.readtext(license_plate_crop)
    
    for detection in detections:
        bbox, text, score = detection
        
        text = text.upper().replace(' ', '')
        
        if score > 0.5:
            return format_license(text), score
    
    return None, None

def format_license(text):
    """
    Format the license plate text by converting characters using the license plate character mapping.
    
    Args:
        text (str): Raw license plate text.
        
    Returns:
        str: Formatted license plate text.
    """
    license_plate_tokens = []
    mapping = {
        '0': ['D', 'O'],
        '1': ['I', 'L'],
        '2': ['Z'],
        '3': ['8'],
        '4': ['A'],
        '5': ['S'],
        '6': ['G'],
        '7': ['T'],
        '8': ['B'],
        '9': ['g']
    }
    
    for char in text:
        if char in string.ascii_uppercase:
            license_plate_tokens.append(char)
        elif char in mapping:
            license_plate_tokens.append(char)
        else:
            for num, letters in mapping.items():
                if char in letters:
                    license_plate_tokens.append(num)
                    break
            else:
                license_plate_tokens.append(char)
    
    return ''.join(license_plate_tokens)

def write_csv(results, output_path):
    """
    Write the results to a CSV file.
    
    Args:
        results (dict): Dictionary containing the results.
        output_path (str): Path to the output CSV file.
    """
    with open(output_path, 'w') as f:
        f.write('{},{},{},{},{},{},{}\n'.format('frame_nmr', 'car_id', 'car_bbox',
                                                'license_plate_bbox', 'license_plate_bbox_score', 'license_number',
                                                'license_number_score'))

        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():
                print(results[frame_nmr][car_id])
                if 'car' in results[frame_nmr][car_id].keys() and \
                   'license_plate' in results[frame_nmr][car_id].keys() and \
                   'text' in results[frame_nmr][car_id]['license_plate'].keys():
                    f.write('{},{},{},{},{},{},{}\n'.format(frame_nmr,
                                                            car_id,
                                                            '[{} {} {} {}]'.format(
                                                                results[frame_nmr][car_id]['car']['bbox'][0],
                                                                results[frame_nmr][car_id]['car']['bbox'][1],
                                                                results[frame_nmr][car_id]['car']['bbox'][2],
                                                                results[frame_nmr][car_id]['car']['bbox'][3]),
                                                            '[{} {} {} {}]'.format(
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][0],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][1],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][2],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][3]),
                                                            results[frame_nmr][car_id]['license_plate']['bbox_score'],
                                                            results[frame_nmr][car_id]['license_plate']['text'],
                                                            results[frame_nmr][car_id]['license_plate']['text_score'])
                            )

def get_car(license_plate, vehicle_track_ids):
    """
    Retrieve the vehicle coordinates and ID based on the license plate coordinates.
    
    Args:
        license_plate (tuple): Tuple containing the coordinates of the license plate (x1, y1, x2, y2, score, class_id).
        vehicle_track_ids (list): List of vehicle track IDs and their corresponding coordinates.
        
    Returns:
        tuple: Tuple containing the vehicle coordinates (x1, y1, x2, y2) and ID.
    """
    x1, y1, x2, y2, score, class_id = license_plate

    foundIt = False
    for j in range(len(vehicle_track_ids)):
        xcar1, ycar1, xcar2, ycar2, car_id = vehicle_track_ids[j]

        if x1 > xcar1 and y1 > ycar1 and x2 < xcar2 and y2 < ycar2:
            car_indx = j
            foundIt = True
            break

    if foundIt:
        return vehicle_track_ids[car_indx]

    return -1, -1, -1, -1, -1
