import cv2
import os
from flask import Flask, request, render_template
from datetime import date, datetime
import numpy as np
import pandas as pd

app = Flask(__name__)

nimgs = 60  # images per user

# Save today's dates
datetoday = date.today().strftime("%m_%d_%y")
datetoday2 = date.today().strftime("%d-%B-%Y")

# Haarcascade
face_detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Required folders
os.makedirs("Attendance", exist_ok=True)
os.makedirs("static/faces", exist_ok=True)
os.makedirs("static/attendance_photos", exist_ok=True)

# Ensure today's attendance file exists
att_file = f"Attendance/Attendance-{datetoday}.csv"
if not os.path.exists(att_file):
    with open(att_file, "w") as f:
        f.write("Name,Roll,Date,Time,Photo")


################################################################
#                     Utility Functions
################################################################

def totalreg():
    return len(os.listdir("static/faces"))


def extract_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return face_detector.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))


################################################################
#                TRAIN LBPH MODEL  (Crash-proof)
################################################################

def train_model():
    faces = []
    labels = []
    label_map = {}
    reverse_map = {}

    users = os.listdir("static/faces")
    label_id = 0

    for user in users:
        label_map[user] = label_id
        reverse_map[label_id] = user

        folder_path = f"static/faces/{user}"

        for imgname in os.listdir(folder_path):
            img_path = os.path.join(folder_path, imgname)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(label_id)

        label_id += 1

    # No faces → no training
    if len(faces) == 0:
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8)
    recognizer.train(faces, np.array(labels))
    recognizer.write("static/lbph_model.xml")

    pd.DataFrame(reverse_map, index=[0]).to_csv("static/label_map.csv", index=False)
    return True


################################################################
#                     IDENTIFY FACE (Safe)
################################################################

def identify_face(face_img):

    # MODEL EXISTS?
    if not os.path.exists("static/lbph_model.xml"):
        return None

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # SAFE READ → catch corruption
    try:
        recognizer.read("static/lbph_model.xml")
    except:
        print("❗ Model corrupt → retraining...")
        train_model()
        return None

    # Load labels
    try:
        label_map = pd.read_csv("static/label_map.csv").to_dict("records")[0]
        label_map = {int(k): v for k, v in label_map.items()}
    except:
        return None

    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    try:
        label, confidence = recognizer.predict(gray)
    except:
        return None

    # STRICT CONFIDENCE FILTER (higher = worse match)
    if confidence > 70:
        return None

    return label_map[label]


################################################################
#                     ATTENDANCE FUNCTIONS
################################################################

def extract_attendance():
    df = pd.read_csv(att_file)

    # Ensure missing columns DO NOT CRASH
    for col in ["Photo"]:
        if col not in df.columns:
            df[col] = ""

    return df["Name"], df["Roll"], df["Date"], df["Time"], df["Photo"], len(df)


def add_attendance(name, face_crop):
    username, userid = name.split("_")

    df = pd.read_csv(att_file)

    # Prevent duplicate attendance
    if str(userid) in df["Roll"].astype(str).values:
        return

    today = datetime.now().strftime("%d-%m-%Y")
    time_now = datetime.now().strftime("%I:%M:%S %p")

    # Save photo
    photo_filename = f"{username}_{userid}_{time_now.replace(':', '-')}.jpg"
    cv2.imwrite(f"static/attendance_photos/{photo_filename}", face_crop)

    # Write attendance
    with open(att_file, "a") as f:
        f.write(f"\n{username},{userid},{today},{time_now},{photo_filename}")


################################################################
#                          ROUTES
################################################################

@app.route("/")
def home():
    names, rolls, dates, times, photos, l = extract_attendance()
    return render_template("home.html",
                           names=names, rolls=rolls, dates=dates,
                           times=times, photos=photos, l=l,
                           totalreg=totalreg(), datetoday2=datetoday2)


@app.route("/listusers")
def listusers():
    users = os.listdir("static/faces")
    names = [u.split("_")[0] for u in users]
    rolls = [u.split("_")[1] for u in users]
    return render_template("listusers.html",
                           userlist=users, names=names, rolls=rolls,
                           l=len(users), totalreg=totalreg(), datetoday2=datetoday2)


@app.route("/deleteuser")
def deleteuser():
    duser = request.args.get("user")

    user_path = f"static/faces/{duser}"
    if os.path.exists(user_path):
        for f in os.listdir(user_path):
            os.remove(f"{user_path}/{f}")
        os.rmdir(user_path)

    # Delete old model
    if os.path.exists("static/lbph_model.xml"):
        os.remove("static/lbph_model.xml")
    if os.path.exists("static/label_map.csv"):
        os.remove("static/label_map.csv")

    # Rebuild
    train_model()

    return listusers()


@app.route("/start")
def start():

    # If model not found → retrain
    if not os.path.exists("static/lbph_model.xml"):
        train_model()

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = extract_faces(frame)

        for (x, y, w, h) in faces:
            face_crop = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face_crop, (200, 200))

            identified = identify_face(face_resized)

            if identified:
                add_attendance(identified, face_crop)
                color = (0, 255, 0)
                text = identified
            else:
                color = (0, 0, 255)
                text = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    return home()


@app.route("/adduser")
def adduserpage():
    return render_template("adduser.html", totalreg=totalreg(), datetoday2=datetoday2)


@app.route("/add", methods=["POST"])
def add():
    username = request.form["newusername"]
    userid = request.form["newuserid"]

    folder = f"static/faces/{username}_{userid}"
    os.makedirs(folder, exist_ok=True)

    cap = cv2.VideoCapture(0)
    i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = extract_faces(frame)

        for (x, y, w, h) in faces:
            face_gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            face_gray = cv2.resize(face_gray, (200, 200))
            cv2.imwrite(f"{folder}/{i}.jpg", face_gray)
            i += 1
            cv2.waitKey(600)

        cv2.putText(frame, f"Capturing {i}/{nimgs}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Add User", frame)

        if i >= nimgs:
            break

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    train_model()

    return home()


@app.route("/report")
def report():
    files = sorted([f for f in os.listdir("Attendance") if f.endswith(".csv")], reverse=True)
    return render_template("report.html", files=files)


@app.route("/view_report")
def view_report():
    filename = request.args.get("file")
    df = pd.read_csv(f"Attendance/{filename}")
    return render_template("view_report.html",
                           filename=filename,
                           names=df["Name"],
                           rolls=df["Roll"],
                           dates=df["Date"],
                           times=df["Time"],
                           photos=df["Photo"],
                           l=len(df))


if __name__ == "__main__":
    app.run(debug=True)
