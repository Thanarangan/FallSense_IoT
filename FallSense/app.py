import cv2
import mediapipe as mp
import time
import math
import face_recognition
import os
import smtplib
import numpy as np
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, Response, render_template, request, redirect, url_for, session, flash, jsonify
import psycopg2
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

# -------------------- UTILITY FUNCTIONS --------------------
def get_time_ago(timestamp):
    now = datetime.now()
    delta = now - timestamp
    
    if delta.days > 0:
        if delta.days == 1:
            return "yesterday"
        elif delta.days < 7:
            return f"{delta.days} days ago"
        elif delta.days < 30:
            weeks = delta.days // 7
            return f"{weeks} {'week' if weeks == 1 else 'weeks'} ago"
        else:
            months = delta.days // 30
            return f"{months} {'month' if months == 1 else 'months'} ago"
    else:
        hours = delta.seconds // 3600
        if hours > 0:
            return f"{hours} {'hour' if hours == 1 else 'hours'} ago"
        minutes = (delta.seconds % 3600) // 60
        if minutes > 0:
            return f"{minutes} {'minute' if minutes == 1 else 'minutes'} ago"
        return "just now"

# -------------------- DATABASE SETUP --------------------
def get_db_connection():
    return psycopg2.connect(
        dbname="fallsense",
        user="postgres",
        password="8870",
        host="localhost",
        port="5432"
    )

def get_db_cursor():
    global conn
    try:
        # Test if connection is still alive
        test_cursor = conn.cursor()
        test_cursor.execute('SELECT 1')
        test_cursor.close()
    except (psycopg2.OperationalError, psycopg2.InterfaceError, AttributeError):
        # Reconnect if connection is dead
        conn = get_db_connection()
    return conn.cursor()

# Initial connection
conn = get_db_connection()
cursor = conn.cursor()

# Add a test fall event if none exists
try:
    cursor.execute("SELECT COUNT(*) FROM fall_events WHERE child_id = 4")
    if cursor.fetchone()[0] == 0:
        cursor.execute("""
            INSERT INTO fall_events (child_id, fall_time, alert_sent) 
            VALUES (4, CURRENT_TIMESTAMP, true)
        """)
        conn.commit()
        print("Added test fall event for child ID 4")
except Exception as e:
    conn.rollback()
    print(f"Error adding test fall event: {e}")

# -------------------- EMAIL FUNCTION --------------------
def send_email(subject, body, to_email):
    sender_email = "spidytingsense@gmail.com"
    sender_password = "defl nmzw zuux gdfa"  # App Password

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = to_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        print(f"Alert sent to {to_email}")
    except Exception as e:
        print("Error sending email:", e)

# -------------------- FACE RECOGNITION --------------------
known_encodings, known_names = [], []
faces_dir = "faces"
if os.path.exists(faces_dir):
    for file in os.listdir(faces_dir):
        if file.endswith((".jpg", ".png")):
            try:
                img = face_recognition.load_image_file(f"{faces_dir}/{file}")
                encodings = face_recognition.face_encodings(img)
                if encodings:
                    known_encodings.append(encodings[0])
                    known_names.append(os.path.splitext(file)[0])
                    print(f"Loaded face: {os.path.splitext(file)[0]}")
            except Exception as e:
                print(f"Error loading face {file}: {e}")
else:
    print(f"Warning: '{faces_dir}' directory not found")

# -------------------- FALL DETECTION --------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils
last_height, fall_start_time, fall_alert_sent = None, None, False

def create_error_frame():
    """Create a black frame with error message"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = "Camera not available"
    font_scale = 1
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    
    # Calculate text position to center it
    text_x = (frame.shape[1] - text_size[0]) // 2
    text_y = (frame.shape[0] + text_size[1]) // 2
    
    # Add text to frame
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness)
    return frame

def initialize_camera():
    """Try IP camera first, if fails, fall back to default camera"""
    # First try IP camera
    cap = cv2.VideoCapture("http://10.33.96.52:81/stream")
    if not cap.isOpened():
        print("IP camera connection failed, trying default camera")
        # Try default camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Default camera connection failed")
            return None
    return cap

cap = initialize_camera()

def calculate_angle(p1, p2):
    """Calculate angle between two points"""
    return abs(math.degrees(math.atan2(p1.y - p2.y, p1.x - p2.x)))

# -------------------- FLASK APP --------------------
app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-this-in-production'

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'caretaker_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Store last known faces and pose for smoother detection
last_faces, last_names, last_pose_landmarks = [], [], None

def generate_frames():
    """Generate video frames with fall detection"""
    global last_height, fall_start_time, fall_alert_sent
    global last_faces, last_names, last_pose_landmarks
    global cap, conn

    frame_count = 0

    while True:
        # Always check if camera is open, and try to reinitialize if not
        if cap is None or not cap.isOpened():
            while cap is None or not cap.isOpened():
                cap = initialize_camera()
                if cap is None:
                    error_frame = create_error_frame()
                    ret, buffer = cv2.imencode('.jpg', error_frame)
                    yield (b'--frame\r\n'
                          b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                    time.sleep(1)
                else:
                    break

        ret, frame = cap.read()
        if not ret:
            # Try to reinitialize camera until a frame is read
            while not ret:
                cap = initialize_camera()
                if cap is None or not cap.isOpened():
                    error_frame = create_error_frame()
                    ret2, buffer = cv2.imencode('.jpg', error_frame)
                    yield (b'--frame\r\n'
                          b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                    time.sleep(1)
                    ret = False
                else:
                    ret, frame = cap.read()
            if not ret:
                continue

        frame = cv2.resize(frame, (640, 480))

        # Brighten frame for low-light conditions
        alpha, beta = 2.0, 50  # Increase brightness and contrast
        bright_frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
        rgb = cv2.cvtColor(bright_frame, cv2.COLOR_BGR2RGB)

        frame_count += 1
        status = "SAFE"

        # ---- Process every 3rd frame for performance ----
        if frame_count % 3 == 0:
            # Face recognition
            faces = face_recognition.face_locations(rgb)
            encodings = face_recognition.face_encodings(rgb, faces)
            names = []

            for enc, face in zip(encodings, faces):
                matches = face_recognition.compare_faces(known_encodings, enc)
                if True in matches:
                    idx = matches.index(True)
                    name = known_names[idx]
                else:
                    name = "Unknown"
                names.append(name)

            last_faces = faces
            last_names = names

            # Pose detection
            results = pose.process(rgb)
            last_pose_landmarks = results.pose_landmarks
        else:
            # Reuse previous frame info for smoother streaming
            faces = last_faces
            names = last_names
            results = type('obj', (object,), {'pose_landmarks': last_pose_landmarks})()

        # ---- Draw faces ----
        for face, name in zip(faces, names):
            top, right, bottom, left = face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # ---- Pose & fall detection ----
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            lm = results.pose_landmarks.landmark
            left_shoulder = lm[11]
            right_shoulder = lm[12]
            left_hip = lm[23]
            right_hip = lm[24]

            shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
            hip_y = (left_hip.y + right_hip.y) / 2
            body_vertical = abs(shoulder_y - hip_y)
            torso_angle = calculate_angle(left_shoulder, left_hip)

            if last_height is None:
                last_height = shoulder_y

            # Detect potential fall
            if shoulder_y - last_height > 0.12:
                fall_start_time = time.time()

            if fall_start_time and (time.time() - fall_start_time > 0.6) and (torso_angle < 50 or body_vertical < 0.15):
                status = "FALL DETECTED!"
                if not fall_alert_sent and names:
                    try:
                        # Get a fresh cursor for this database operation
                        local_cursor = get_db_cursor()
                        
                        # Fetch child info from DB
                        local_cursor.execute(
                            "SELECT id, parent_email, caretaker_email FROM children WHERE child_name = %s", 
                            (names[0],)
                        )
                        child = local_cursor.fetchone()
                        
                        if child:
                            child_id, parent_email, caretaker_email = child
                            emails = [email for email in [parent_email, caretaker_email] if email]
                            
                            # Send email alerts
                            for email in emails:
                                send_email("Fall Alert!", f"Fall detected for {names[0]}", email)
                            
                            # Log the fall event
                            local_cursor.execute(
                                "INSERT INTO fall_events (child_id, fall_time, alert_sent) VALUES (%s, %s, %s)",
                                (child_id, datetime.now(), True)
                            )
                            conn.commit()
                            fall_alert_sent = True
                            print(f"Fall event logged for {names[0]}")
                        
                        local_cursor.close()
                        
                    except Exception as e:
                        conn.rollback()
                        print(f"Error logging fall event: {e}")
            else:
                fall_alert_sent = False

            last_height = shoulder_y

        # ---- Display status ----
        color = (0, 255, 0) if status == "SAFE" else (0, 0, 255)
        cv2.putText(frame, status, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        # Encode frame for Flask streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# -------------------- FLASK ROUTES --------------------
@app.route('/')
def index():
    """Landing page"""
    try:
        return render_template('landing.html', now=datetime.now(), caretaker_name=session.get('caretaker_name'))
    except Exception as e:
        print(f"Error rendering landing page: {e}")
        return redirect(url_for('login'))

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html', caretaker_name=session.get('caretaker_name'))

@app.route('/contact')
def contact():
    """Contact page"""
    return render_template('contact.html', caretaker_name=session.get('caretaker_name'))

@app.route('/contact_submit', methods=['POST'])
def contact_submit():
    """Handle contact form submission"""
    name = request.form.get('name')
    email = request.form.get('email')
    subject = request.form.get('subject')
    message = request.form.get('message')
    
    try:
        # Send email notification
        email_body = f"New contact form submission:\n\nName: {name}\nEmail: {email}\nSubject: {subject}\n\nMessage:\n{message}"
        send_email("Contact Form Submission", email_body, "support@fallsense.example")
        flash('Thank you for your message! We will get back to you soon.', 'success')
    except Exception as e:
        flash('Sorry, there was an error sending your message. Please try again later.', 'error')
        print(f"Error sending contact form email: {e}")
    
    return redirect(url_for('contact'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page and handler"""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            return render_template('login.html', error='Please provide both email and password')
        
        try:
            local_cursor = get_db_cursor()
            local_cursor.execute("SELECT id, name, password FROM caretakers WHERE email = %s", (email,))
            caretaker = local_cursor.fetchone()
            local_cursor.close()
            conn.commit()
            
            if caretaker and check_password_hash(caretaker[2], password):
                session['caretaker_id'] = caretaker[0]
                session['caretaker_name'] = caretaker[1]
                flash('Login successful!', 'success')
                return redirect(url_for('dashboard'))
            else:
                return render_template('login.html', error='Invalid email or password')
        except Exception as e:
            conn.rollback()
            print(f"Login error: {e}")
            return render_template('login.html', error='Database error occurred')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Signup page and handler"""
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not all([name, email, password, confirm_password]):
            return render_template('signup.html', error='All fields are required')
        
        if password != confirm_password:
            return render_template('signup.html', error='Passwords do not match')
        
        try:
            local_cursor = get_db_cursor()
            
            # Check if email already exists
            local_cursor.execute("SELECT id FROM caretakers WHERE email = %s", (email,))
            if local_cursor.fetchone():
                local_cursor.close()
                conn.commit()
                return render_template('signup.html', error='Email already registered')
            
            # Hash password and insert new caretaker
            hashed_password = generate_password_hash(password)
            local_cursor.execute(
                "INSERT INTO caretakers (name, email, password) VALUES (%s, %s, %s) RETURNING id",
                (name, email, hashed_password)
            )
            caretaker_id = local_cursor.fetchone()[0]
            local_cursor.close()
            conn.commit()
            
            session['caretaker_id'] = caretaker_id
            session['caretaker_name'] = name
            flash('Account created successfully!', 'success')
            return redirect(url_for('dashboard'))
        except Exception as e:
            conn.rollback()
            print(f"Signup error: {e}")
            return render_template('signup.html', error='An error occurred during registration')
    
    return render_template('signup.html')

@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard showing recent fall incidents"""
    try:
        local_cursor = get_db_cursor()
        
        # Fetch fall incidents
        local_cursor.execute("""
            SELECT 
                fe.id as incident_id,
                fe.fall_time,
                c.child_name,
                c.parent_email,
                c.caretaker_email,
                fe.alert_sent
            FROM fall_events fe
            JOIN children c ON fe.child_id = c.id
            ORDER BY fe.fall_time DESC
            LIMIT 15
        """)
        
        rows = local_cursor.fetchall()
        
        incidents = [
            {
                'incident_id': row[0],
                'fall_time': row[1],
                'child_name': row[2],
                'parent_email': row[3],
                'caretaker_email': row[4],
                'alert_sent': row[5],
                'time_ago': get_time_ago(row[1])
            } 
            for row in rows
        ]
        
        local_cursor.close()
        conn.commit()
        
        return render_template('dashboard.html', 
                             incidents=incidents,
                             caretaker_name=session.get('caretaker_name'))
                                
    except Exception as e:
        conn.rollback()
        print(f"Dashboard error: {e}")
        return render_template('dashboard.html', 
                             incidents=[],
                             caretaker_name=session.get('caretaker_name'),
                             error=f"Error loading incidents: {str(e)}")

@app.route('/add_child', methods=['POST'])
@login_required
def add_child():
    """Add a new child to the system"""
    child_name = request.form.get('child_name')
    parent_email = request.form.get('parent_email')
    caretaker_email = request.form.get('caretaker_email')
    
    if not child_name:
        flash('Child name is required', 'error')
        return redirect(url_for('dashboard'))
    
    try:
        local_cursor = get_db_cursor()
        local_cursor.execute(
            "INSERT INTO children (child_name, parent_email, caretaker_email) VALUES (%s, %s, %s)",
            (child_name, parent_email, caretaker_email)
        )
        local_cursor.close()
        conn.commit()
        flash('Child registered successfully!', 'success')
    except Exception as e:
        conn.rollback()
        flash(f'Error registering child: {str(e)}', 'error')
        print(f"Add child error: {e}")
    
    return redirect(url_for('dashboard'))

@app.route('/logout')
def logout():
    """Logout and clear session"""
    session.clear()
    flash('You have been logged out successfully', 'success')
    return redirect(url_for('login'))

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# -------------------- DIAGNOSTIC ROUTES --------------------
@app.route('/diagnostic')
@login_required
def diagnostic():
    """Diagnostic endpoint to check database status"""
    try:
        local_cursor = get_db_cursor()
        
        # Check children table
        local_cursor.execute("SELECT COUNT(*) FROM children")
        children_count = local_cursor.fetchone()[0]
        
        # Check fall_events table
        local_cursor.execute("SELECT COUNT(*) FROM fall_events")
        events_count = local_cursor.fetchone()[0]
        
        # Get table structures
        local_cursor.execute("""
            SELECT column_name, data_type 
            FROM information_schema.columns 
            WHERE table_name = 'children'
            ORDER BY ordinal_position
        """)
        children_columns = local_cursor.fetchall()
        
        local_cursor.execute("""
            SELECT column_name, data_type 
            FROM information_schema.columns 
            WHERE table_name = 'fall_events'
            ORDER BY ordinal_position
        """)
        events_columns = local_cursor.fetchall()
        
        local_cursor.close()
        
        diagnostic_info = {
            'children_count': children_count,
            'events_count': events_count,
            'children_columns': [{'name': col[0], 'type': col[1]} for col in children_columns],
            'events_columns': [{'name': col[0], 'type': col[1]} for col in events_columns]
        }
        
        return jsonify(diagnostic_info)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------------------- RUN SERVER --------------------
if __name__ == '__main__':
    try:
        print("Starting FallSense application...")
        print(f"Loaded {len(known_names)} known faces: {known_names}")
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        if cap is not None:
            cap.release()
        if conn:
            conn.close()
        print("Cleanup complete")