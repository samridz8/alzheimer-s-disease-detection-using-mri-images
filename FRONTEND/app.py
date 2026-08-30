from flask import Flask, render_template, request, redirect, url_for
import os
import sys

from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    jwt_required,
    get_jwt_identity,
    set_access_cookies,
    unset_jwt_cookies
)
from werkzeug.utils import secure_filename
from datetime import timedelta, datetime, timezone


# ============================================================
# ALLOW ACCESS TO predict.py OUTSIDE FRONTEND
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

sys.path.append(PROJECT_DIR)

from predict import predict_image


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

DATABASE_FOLDER = os.path.join(BASE_DIR, "database")
os.makedirs(DATABASE_FOLDER, exist_ok=True)

DATABASE_PATH = os.path.join(
    DATABASE_FOLDER,
    "alzheimer.db"
)

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + DATABASE_PATH
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False


# ============================================================
# JWT CONFIGURATION
# ============================================================

app.config["JWT_SECRET_KEY"] = (
    "AlzheimerSystem_2026_X9kP7mQ2_SecureKey"
)

app.config["JWT_TOKEN_LOCATION"] = ["cookies"]

app.config["JWT_ACCESS_COOKIE_NAME"] = "access_token_cookie"

app.config["JWT_COOKIE_SECURE"] = False

app.config["JWT_COOKIE_HTTPONLY"] = True

app.config["JWT_COOKIE_SAMESITE"] = "Lax"

app.config["JWT_COOKIE_CSRF_PROTECT"] = False

app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=8)


# ============================================================
# INITIALIZE EXTENSIONS
# ============================================================

db = SQLAlchemy(app)

bcrypt = Bcrypt(app)

jwt = JWTManager(app)


# ============================================================
# UPLOAD CONFIGURATION
# ============================================================

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# DOCTOR DATABASE MODEL
# ============================================================

class Doctor(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    email = db.Column(
        db.String(120),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(200),
        nullable=False
    )



class Patient(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctor.id"),
        nullable=False
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    age = db.Column(
        db.Integer,
        nullable=False
    )

    sex = db.Column(
        db.String(20),
        nullable=False
    )

    contact = db.Column(
        db.String(50)
    )

    medical_history = db.Column(
        db.Text
    )

    symptoms = db.Column(
        db.Text
    )

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
)



# ============================================================
# MRI REPORT DATABASE MODEL
# ============================================================

class Report(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patient.id"),
        nullable=False
    )

    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("doctor.id"),
        nullable=False
    )

    filename = db.Column(
        db.String(255),
        nullable=False
    )

    prediction = db.Column(
        db.String(100),
        nullable=False
    )

    confidence = db.Column(
        db.Float,
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )

# ============================================================
# CREATE DATABASE
# ============================================================

with app.app_context():

    db.create_all()


# ============================================================
# JWT ERROR HANDLING
# ============================================================

@jwt.unauthorized_loader
def unauthorized_callback(error):

    return redirect(url_for("login"))


@jwt.expired_token_loader
def expired_token_callback(jwt_header, jwt_payload):

    return redirect(url_for("login"))


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return redirect(url_for("login"))


# ============================================================
# DOCTOR REGISTRATION
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "GET":

        return render_template(
            "register.html"
        )

    name = request.form.get("name", "").strip()

    email = request.form.get("email", "").strip().lower()

    password = request.form.get("password", "")


    # Check empty fields

    if not name or not email or not password:

        return render_template(
            "register.html",
            error="All fields are required."
        )


    # Check if doctor already exists

    existing_doctor = Doctor.query.filter_by(
        email=email
    ).first()


    if existing_doctor:

        return render_template(
            "register.html",
            error="An account with this email already exists."
        )


    # Hash password

    hashed_password = bcrypt.generate_password_hash(
        password
    ).decode("utf-8")


    # Create doctor

    doctor = Doctor(
        name=name,
        email=email,
        password=hashed_password
    )


    db.session.add(doctor)

    db.session.commit()


    return redirect(
        url_for("login")
    )


# ============================================================
# DOCTOR LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "GET":

        return render_template(
            "login.html"
        )


    email = request.form.get(
        "email",
        ""
    ).strip().lower()

    password = request.form.get(
        "password",
        ""
    )


    # Find doctor

    doctor = Doctor.query.filter_by(
        email=email
    ).first()


    # Invalid email

    if not doctor:

        return render_template(
            "login.html",
            error="Invalid email or password."
        )


    # Invalid password

    if not bcrypt.check_password_hash(
        doctor.password,
        password
    ):

        return render_template(
            "login.html",
            error="Invalid email or password."
        )


    # Create JWT

    access_token = create_access_token(
        identity=str(doctor.id)
    )


    # Redirect to dashboard

    response = redirect(
        url_for("dashboard")
    )


    # Store JWT in secure HTTP-only cookie

    set_access_cookies(
        response,
        access_token
    )


    return response


# ============================================================
# DOCTOR DASHBOARD
# ============================================================

@app.route("/dashboard")
@jwt_required()
def dashboard():

    doctor_id = get_jwt_identity()


    doctor = db.session.get(
    Doctor,
    int(doctor_id)
)


    if not doctor:

        return redirect(
            url_for("login")
        )


    return render_template(
        "dashboard.html",
        doctor=doctor
    )

# ============================================================
# REGISTER PATIENT
# ============================================================

@app.route(
    "/patients/register",
    methods=["GET", "POST"]
)
@jwt_required()
def register_patient():

    doctor_id = int(get_jwt_identity())

    # Show registration page
    if request.method == "GET":

        return render_template(
            "register_patient.html"
        )

    # Get patient information
    name = request.form.get(
        "name",
        ""
    ).strip()

    age = request.form.get(
        "age",
        ""
    ).strip()

    sex = request.form.get(
        "sex",
        ""
    ).strip()

    contact = request.form.get(
        "contact",
        ""
    ).strip()

    medical_history = request.form.get(
        "medical_history",
        ""
    ).strip()

    symptoms = request.form.get(
        "symptoms",
        ""
    ).strip()


    # Check required fields
    if not name or not age or not sex:

        return render_template(
            "register_patient.html",
            error="Name, age and sex are required."
        )


    # Convert age to number
    try:

        age = int(age)

    except ValueError:

        return render_template(
            "register_patient.html",
            error="Age must be a valid number."
        )


    # Validate age
    if age <= 0 or age > 120:

        return render_template(
            "register_patient.html",
            error="Please enter a valid age."
        )


    # Create patient
    patient = Patient(

        doctor_id=doctor_id,

        name=name,

        age=age,

        sex=sex,

        contact=contact,

        medical_history=medical_history,

        symptoms=symptoms

    )


    # Save patient to database
    db.session.add(patient)

    db.session.commit()


    # Go to patient list
    return redirect(
        url_for("view_patients")
    )


# ============================================================
# VIEW PATIENTS
# ============================================================

@app.route("/patients")
@jwt_required()
def view_patients():

    doctor_id = int(get_jwt_identity())

    patients = Patient.query.filter_by(
        doctor_id=doctor_id
    ).order_by(
        Patient.created_at.desc()
    ).all()

    return render_template(
        "patients.html",
        patients=patients
    )


@app.route("/patients/<int:patient_id>")
@jwt_required()
def view_patient(patient_id):

    doctor_id = int(get_jwt_identity())

    patient = Patient.query.filter_by(
        id=patient_id,
        doctor_id=doctor_id
    ).first()

    if not patient:
        return redirect(url_for("view_patients"))

    patient_reports = Report.query.filter_by(
        patient_id=patient.id,
        doctor_id=doctor_id
    ).order_by(
        Report.created_at.desc()
    ).all()

    return render_template(
        "patient_detail.html",
        patient=patient,
        reports=patient_reports
    )


# ============================================================
# DELETE PATIENT
# ============================================================

@app.route("/patients/delete/<int:patient_id>", methods=["POST"])
@jwt_required()
def delete_patient(patient_id):

    doctor_id = int(get_jwt_identity())

    # Only allow a doctor to delete their own patient
    patient = Patient.query.filter_by(
        id=patient_id,
        doctor_id=doctor_id
    ).first()

    if not patient:
        return redirect(url_for("view_patients"))

    # Get all MRI reports belonging to this patient
    patient_reports = Report.query.filter_by(
        patient_id=patient.id
    ).all()

    # Delete uploaded MRI files that are no longer used by another report
    for report in patient_reports:
        filename = report.filename

        other_report = Report.query.filter(
            Report.filename == filename,
            Report.id != report.id
        ).first()

        if not other_report:
            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass

        db.session.delete(report)

    # Delete the patient
    db.session.delete(patient)
    db.session.commit()

    return redirect(url_for("view_patients"))


# ============================================================
# PREVIOUS REPORTS
# ============================================================

@app.route("/reports")
@jwt_required()
def reports():

    doctor_id = int(get_jwt_identity())

    reports = Report.query.filter_by(
        doctor_id=doctor_id
    ).order_by(
        Report.created_at.desc()
    ).all()

    return render_template(
        "reports.html",
        reports=reports
    )


@app.route("/reports/<int:report_id>")
@jwt_required()
def view_report(report_id):

    doctor_id = int(get_jwt_identity())

    report = Report.query.filter_by(
        id=report_id,
        doctor_id=doctor_id
    ).first()

    if not report:
        return redirect(url_for("reports"))

    patient = Patient.query.filter_by(
        id=report.patient_id,
        doctor_id=doctor_id
    ).first()

    if not patient:
        return redirect(url_for("reports"))

    return render_template(
        "report_detail.html",
        report=report,
        patient=patient
    )


# ============================================================
# ANALYZE MRI FOR SPECIFIC PATIENT
# ============================================================

@app.route(
    "/analyze/<int:patient_id>",
    methods=["GET", "POST"]
)
@jwt_required()
def analyze_patient(patient_id):

    doctor_id = int(get_jwt_identity())

    # Find patient belonging to logged-in doctor
    patient = Patient.query.filter_by(
        id=patient_id,
        doctor_id=doctor_id
    ).first()

    # Patient does not exist or does not belong to this doctor
    if not patient:

        return redirect(
            url_for("view_patients")
        )

    prediction = None
    confidence = None
    filename = None

    if request.method == "POST":

        file = request.files.get(
            "file"
        )

        if file and file.filename:

            # Make filename safe
            safe_filename = secure_filename(
                file.filename
            )

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                safe_filename
            )

            # Save MRI/image
            file.save(filepath)

            # Existing AI prediction
            prediction, confidence = predict_image(
                filepath
            )

            filename = safe_filename

            # Save report for this patient
            report = Report(
                patient_id=patient.id,
                doctor_id=doctor_id,
                filename=filename,
                prediction=prediction,
                confidence=float(confidence)
            )

            db.session.add(report)
            db.session.commit()

    return render_template(
        "analyze_patient.html",
        patient=patient,
        prediction=prediction,
        confidence=confidence,
        filename=filename
    )



# ============================================================
# MRI ANALYSIS
# ============================================================

@app.route(
    "/analyze",
    methods=["GET", "POST"]
)
@jwt_required()
def analyze():

    prediction = None

    confidence = None

    filename = None


    if request.method == "POST":

        file = request.files.get(
            "file"
        )


        if file and file.filename:

            # Make filename safe

            safe_filename = secure_filename(
                file.filename
            )


            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                safe_filename
            )


            # Save MRI/image

            file.save(filepath)


            # Existing AI prediction

            prediction, confidence = predict_image(
                filepath
            )


            filename = safe_filename


    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        filename=filename
    )


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    response = redirect(
        url_for("login")
    )


    # Remove JWT cookie

    unset_jwt_cookies(
        response
    )


    return response


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )


    if len(sys.argv) > 1:

        try:

            port = int(
                sys.argv[-1]
            )

        except ValueError:

            pass


    app.run(
        debug=True,
        port=port
    )
