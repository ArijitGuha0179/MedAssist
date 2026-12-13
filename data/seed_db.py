"""Build data/hospital.db from data/HOSPITAL_SPEC.md (all data fictional).

Run from the project root:  python -m data.seed_db  [--start 2026-12-14]
"""
import argparse
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SPEC = DATA_DIR / "HOSPITAL_SPEC.md"
DB = DATA_DIR / "hospital.db"
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ---------- 0. schema ----------
SCHEMA = """
CREATE TABLE doctors (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, department TEXT NOT NULL,
  start_time TEXT, end_time TEXT, room TEXT);   -- OPD weekdays live only in doctor_days
CREATE TABLE slots (
  id INTEGER PRIMARY KEY, doctor_id INTEGER NOT NULL REFERENCES doctors(id),
  date TEXT NOT NULL, time TEXT NOT NULL, is_booked INTEGER NOT NULL DEFAULT 0,
  UNIQUE (doctor_id, date, time));
CREATE TABLE appointments (
  id INTEGER PRIMARY KEY, patient_name TEXT NOT NULL, phone TEXT NOT NULL,
  slot_id INTEGER NOT NULL REFERENCES slots(id), status TEXT NOT NULL DEFAULT 'booked');
CREATE TABLE beds (
  ward TEXT PRIMARY KEY, total INTEGER NOT NULL, occupied INTEGER NOT NULL,
  CHECK (occupied BETWEEN 0 AND total));
CREATE TABLE bed_waitlist (
  id INTEGER PRIMARY KEY, patient_name TEXT NOT NULL, phone TEXT NOT NULL,
  ward TEXT NOT NULL REFERENCES beds(ward), status TEXT NOT NULL DEFAULT 'waiting');
CREATE TABLE medicine_stock (name TEXT PRIMARY KEY, in_stock INTEGER NOT NULL);
CREATE TABLE lab_reports (
  report_id TEXT PRIMARY KEY, opd_number TEXT NOT NULL, patient_phone TEXT NOT NULL,
  test TEXT NOT NULL, status TEXT NOT NULL);
-- one row per doctor per OPD weekday: 'Mon–Fri' becomes 5 rows, so SQL can use WHERE weekday = 'Wed'
CREATE TABLE doctor_days (
  doctor_id INTEGER NOT NULL REFERENCES doctors(id), weekday TEXT NOT NULL,
  PRIMARY KEY (doctor_id, weekday));
-- patient words -> department ("knee" -> Orthopedics): domain knowledge kept as data, not in the prompt
CREATE TABLE department_keywords (
  keyword TEXT NOT NULL, department TEXT NOT NULL, PRIMARY KEY (keyword, department));
"""


# ---------- 1. doctors: parsed from the spec (single source of truth) ----------
def parse_doctors():
    """Rows of the '## 4. Doctors' markdown table -> list of dicts."""
    text = SPEC.read_text(encoding="utf-8")
    section = text.split("## 4. Doctors")[1].split("\n## ")[0]
    doctors = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or not cells[0].isdigit():      # skip header and |---| rows
            continue
        _, name, dept, days, hours, room = cells
        # "9:00–13:00" -> ("09:00", "13:00"); "24×7" -> no OPD hours. Note: en dash "–"
        start, end = ([t.zfill(5) for t in hours.split("–")] if "–" in hours else (None, None))
        doctors.append(dict(name=name, department=dept, days=days,
                            start_time=start, end_time=end, room=room))
    return doctors


def parse_days(days):
    """'Mon, Wed, Fri' / 'Mon–Sat' / 'Sat' -> weekday numbers; 'Rotating shifts' -> []."""
    result = []
    for part in days.split(","):
        part = part.strip()
        if "–" in part:                                     # a range like Mon–Fri
            a, b = (DAY_NAMES.index(x) for x in part.split("–"))
            result += list(range(a, b + 1))
        elif part in DAY_NAMES:
            result.append(DAY_NAMES.index(part))
    return result


# ---------- 2. slots: generated from each doctor's OPD days and hours ----------
def make_slots(doctors, start_day, n_days=14, minutes=30, booked_share=0.3):
    rows = []
    for doc_id, d in enumerate(doctors, start=1):           # ids match insert order
        weekdays = parse_days(d["days"])
        if not weekdays or not d["start_time"]:            # emergency doctors: no OPD slots
            continue
        for i in range(n_days):                            # booking window: 14 days (spec)
            day = start_day + timedelta(days=i)
            if day.weekday() == 6 or day.weekday() not in weekdays:   # Sunday OPD closed
                continue
            t = datetime.strptime(d["start_time"], "%H:%M")
            end = datetime.strptime(d["end_time"], "%H:%M")
            while t < end:
                rows.append((doc_id, day.isoformat(), t.strftime("%H:%M"),
                             int(random.random() < booked_share)))
                t += timedelta(minutes=minutes)
    return rows


# ---------- 3. fixed seed data (fictional) ----------
# totals match the spec: 300 beds = 228 general + 40 ICU + 12 NICU + 20 emergency. ICU full on purpose.
BEDS = [("General", 228, 210), ("ICU", 40, 40), ("NICU", 12, 9), ("Emergency", 20, 14)]

MEDICINES = {   # name -> in stock (1) / out of stock (0)
    "Paracetamol": 1, "Ibuprofen": 1, "Amoxicillin": 1, "Azithromycin": 1, "Cetirizine": 1,
    "Metformin": 1, "Insulin (regular)": 0, "Insulin glargine": 1, "Glimepiride": 1, "Amlodipine": 1,
    "Telmisartan": 1, "Atenolol": 1, "Atorvastatin": 1, "Aspirin": 1, "Clopidogrel": 1,
    "Levothyroxine": 1, "Omeprazole": 1, "Pantoprazole": 1, "Ranitidine": 0, "Ondansetron": 1,
    "ORS": 1, "Salbutamol inhaler": 0, "Budesonide inhaler": 1, "Montelukast": 1, "Prednisolone": 1,
    "Iron + folic acid": 1, "Calcium + vitamin D": 1, "Vitamin B12": 1, "Diclofenac gel": 1, "Tramadol": 0,
    "Ciprofloxacin": 1, "Metronidazole": 1, "Doxycycline": 1, "Fluconazole": 1, "Clotrimazole cream": 1,
    "Permethrin cream": 0, "Furosemide": 1, "Spironolactone": 1, "Enalapril": 1, "Losartan": 1,
}

TESTS = ["Thyroid profile (TSH)", "Complete blood count", "Lipid profile", "HbA1c", "Liver function test",
         "Kidney function test", "Urine routine", "Blood sugar (fasting)", "Vitamin D", "X-ray chest"]
STATUSES = ["sample collected", "processing", "ready"]

WAITLIST = [("Rina Das", "9830011111", "ICU"), ("Abdul Karim", "9830022222", "ICU")]

# Words patients use -> department (lowercase). Add a row here when a new department or symptom appears;
# the SQL agent's prompt never has to change.
DEPARTMENT_KEYWORDS = {
    "Cardiology": ["heart", "chest pain", "palpitations", "ecg", "echo", "angiography", "cardiologist"],
    "Orthopedics": ["bone", "knee", "joint", "back pain", "fracture", "sports injury", "shoulder", "hip",
                    "orthopedic"],
    "Neurology": ["brain", "headache", "migraine", "stroke", "seizure", "epilepsy", "numbness", "neurologist"],
    "Pediatrics": ["child", "children", "baby", "kid", "vaccination", "pediatrician"],
    "Gynecology & Obstetrics": ["pregnancy", "pregnant", "antenatal", "delivery", "periods", "infertility",
                                "lady doctor", "gynecologist"],
    "Dermatology": ["skin", "rash", "acne", "hair", "nail", "itching", "allergy test", "dermatologist"],
    "ENT": ["ear", "nose", "throat", "hearing", "sinus", "tonsil", "ent"],
    "General Medicine": ["fever", "diabetes", "sugar", "blood pressure", "bp", "thyroid", "cough", "cold",
                         "check-up", "physician"],
    "Radiology": ["x-ray", "mri", "ct scan", "ultrasound", "mammography", "scan", "radiologist"],
    "Emergency & Trauma": ["emergency", "accident", "trauma", "ambulance"],
}


def make_doctor_days(doctors):
    """'Mon–Fri' -> rows (id, 'Mon') ... (id, 'Fri'). 'Rotating shifts' (emergency) -> no rows."""
    return [(doc_id, DAY_NAMES[d])
            for doc_id, doc in enumerate(doctors, start=1)
            for d in parse_days(doc["days"])]


def make_lab_reports(n=30):
    rows = [("LR-0001", "12345", "9830000001", "Thyroid profile (TSH)", "ready")]   # eval q43
    for i in range(2, n + 1):
        rows.append((f"LR-{i:04d}", str(12345 + i * 7), f"98300000{i:02d}",
                     random.choice(TESTS), random.choice(STATUSES)))
    return rows


# ---------- 4. build ----------
def build(start_day):
    random.seed(42)                          # same database on every rebuild
    if DB.exists():
        DB.unlink()                          # rebuild from scratch: never append twice
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")  # SQLite ignores REFERENCES without this
    con.executescript(SCHEMA)

    doctors = parse_doctors()
    con.executemany("INSERT INTO doctors (name, department, start_time, end_time, room) "
                    "VALUES (:name, :department, :start_time, :end_time, :room)", doctors)
    con.executemany("INSERT INTO slots (doctor_id, date, time, is_booked) VALUES (?, ?, ?, ?)",
                    make_slots(doctors, start_day))
    con.executemany("INSERT INTO beds VALUES (?, ?, ?)", BEDS)
    con.executemany("INSERT INTO bed_waitlist (patient_name, phone, ward) VALUES (?, ?, ?)", WAITLIST)
    con.executemany("INSERT INTO medicine_stock VALUES (?, ?)", MEDICINES.items())
    con.executemany("INSERT INTO lab_reports VALUES (?, ?, ?, ?, ?)", make_lab_reports())
    con.executemany("INSERT INTO doctor_days VALUES (?, ?)", make_doctor_days(doctors))
    con.executemany("INSERT INTO department_keywords VALUES (?, ?)",
                    [(kw, dept) for dept, kws in DEPARTMENT_KEYWORDS.items() for kw in kws])
    con.commit()

    for table in ["doctors", "slots", "appointments", "beds", "bed_waitlist", "medicine_stock", "lab_reports",
                  "doctor_days", "department_keywords"]:
        print(f"{table:15} {con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]}")
    con.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=date.today().isoformat(), help="first slot date, YYYY-MM-DD")
    build(date.fromisoformat(p.parse_args().start))