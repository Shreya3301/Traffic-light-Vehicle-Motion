import cv2
import numpy as np

# ------------------------------
# Detect Traffic Light Color (in ROI only)
# ------------------------------
def detect_traffic_light(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # HSV ranges
    red_lower1, red_upper1 = np.array([0, 100, 100]), np.array([10, 255, 255])
    red_lower2, red_upper2 = np.array([160, 100, 100]), np.array([180, 255, 255])

    orange_lower, orange_upper = np.array([10, 150, 150]), np.array([30, 255, 255])
    green_lower, green_upper   = np.array([35, 40, 40]), np.array([95, 255, 255])

    # Masks
    red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
    red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
    red_mask = cv2.add(red_mask1, red_mask2)

    orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)
    green_mask  = cv2.inRange(hsv, green_lower, green_upper)

    # Count pixels
    red_count    = cv2.countNonZero(red_mask)
    orange_count = cv2.countNonZero(orange_mask)
    green_count  = cv2.countNonZero(green_mask)

    if red_count > 50:
        return "RED"
    elif orange_count > 50:
        return "ORANGE"
    elif green_count > 50:
        return "GREEN"
    else:
        return "UNKNOWN"

# ------------------------------
# Motion Detection (Frame Differencing)
# ------------------------------
def detect_motion(prev_frame, current_frame):
    gray1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

    gray1 = cv2.GaussianBlur(gray1, (21, 21), 0)
    gray2 = cv2.GaussianBlur(gray2, (21, 21), 0)

    diff = cv2.absdiff(gray1, gray2)
    thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    moving = False
    for cnt in contours:
        if cv2.contourArea(cnt) > 5000:  # Large enough = motion
            moving = True
            break

    return moving

# ------------------------------
# Main Program
# ------------------------------
cap = cv2.VideoCapture(r"C:\Users\mohan\Downloads\16550253-hd_1080_1920_60fps.mp4")

ret, prev_frame = cap.read()
prev_frame = cv2.resize(prev_frame, (640, 480))

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 480))

    # -------------------
    # Define ROI for traffic light (adjust based on video)
    # -------------------
    roi = frame[50:200, 250:400]  # y1:y2, x1:x2
    light = detect_traffic_light(roi)

    # Detect vehicle motion
    moving = detect_motion(prev_frame, frame)

    # Draw ROI box on main frame
    cv2.rectangle(frame, (250, 50), (400, 200), (255, 255, 255), 2)
    cv2.putText(frame, f"Traffic Light: {light}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    if light == "RED" and moving:
        cv2.putText(frame, "🚨 VIOLATION: Moving on RED!", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    elif light == "RED" and not moving:
        cv2.putText(frame, "Stopped - OK", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    elif light == "ORANGE":
        cv2.putText(frame, "⚠ Prepare to Stop", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    elif light == "GREEN" and moving:
        cv2.putText(frame, "Go - Moving OK", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    elif light == "GREEN" and not moving:
        cv2.putText(frame, "Light Green - Vehicle Idle", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Traffic Monitoring", frame)
    prev_frame = frame.copy()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()