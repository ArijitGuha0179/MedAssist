# City Care Government Hospital — Specification (fictional)

> Single source of truth for the project. All docs, the SQLite database and the eval set are generated from this file.
> **Everything here is fictional** — names, phone numbers and address.
> **This is a government hospital: all services are free of cost.** There are no consultation fees, test charges, room charges, deposits, insurance or billing.

## 1. Basic info
| Field | Value |
|---|---|
| Name | City Care Government Hospital |
| Type | 300-bed multi-specialty government hospital |
| Address | 42 Lakeview Road, Sector 5, Newtown, Kolkata 700156 (fictional) |
| Main reception / enquiry | 033-4000-1000 |
| Emergency (24×7) | 033-4000-1111 |
| Ambulance (24×7) | 033-4000-1122 (national emergency: 112, free ambulance: 102) |
| Appointments helpline | 033-4000-1200 (Mon–Sat, 8:00–20:00) |
| Email | care@citycaregovthospital.example |
| Beds | 300 total · 40 ICU · 12 NICU · 20 emergency |
| Parking | Free, basement B1–B2 |
| Cost of services | **Free** — consultation, tests, scans, medicines, admission, surgery, ambulance, food for admitted patients |

## 2. Timings
| Service | Days | Hours |
|---|---|---|
| OPD registration counter | Mon–Sat | 8:00–13:00 |
| OPD (doctor consultation) | Mon–Sat | 9:00–17:00 (Sunday closed, except Emergency) |
| Emergency & Trauma | All days | 24×7 |
| Free pharmacy (drug distribution counter) | All days | 24×7 |
| Lab sample collection | Mon–Sat | 7:00–19:00 · Sunday 7:00–12:00 |
| Radiology (X-ray, CT, MRI) | All days | 8:00–22:00 (emergency scans 24×7) |
| Visiting hours — general wards | All days | 11:00–13:00 and 17:00–19:00 |
| Visiting hours — ICU | All days | 12:00–12:30 and 18:00–18:30 (1 visitor at a time) |
| Medical records desk | Mon–Fri | 10:00–16:00 |
| Canteen | All days | 7:00–22:00 |

## 3. Departments (10)
| # | Department | Location | Head of department | Key services |
|---|---|---|---|---|
| 1 | Cardiology | Block A, Floor 2 | Dr. Arindam Sen | ECG, 2D echo, TMT, angiography, angioplasty, pacemaker |
| 2 | Orthopedics | Block A, Floor 3 | Dr. Meera Iyer | Fracture care, joint replacement, arthroscopy, sports injuries |
| 3 | Neurology | Block B, Floor 2 | Dr. Rahul Bose | Stroke care, EEG, epilepsy, headache & migraine clinic |
| 4 | Pediatrics | Block B, Floor 1 | Dr. Sunita Rao | Child OPD, vaccinations, NICU, growth clinic |
| 5 | Gynecology & Obstetrics | Block C, Floor 1 | Dr. Kavita Mukherjee | Antenatal care, normal & C-section delivery, infertility clinic |
| 6 | Dermatology | Block C, Floor 2 | Dr. Neha Kapoor | Skin, hair & nail clinic, allergy tests |
| 7 | ENT | Block C, Floor 2 | Dr. Vikram Shah | Hearing tests, sinus surgery, tonsil surgery |
| 8 | General Medicine | Block A, Floor 1 | Dr. Prakash Das | Fever, diabetes, BP, thyroid, health check-ups |
| 9 | Radiology | Block B, Ground floor | Dr. Farhan Ali | X-ray, ultrasound, CT, MRI, mammography |
| 10 | Emergency & Trauma | Block A, Ground floor | Dr. Sanjay Ghosh | 24×7 emergency, trauma care, ambulance |

## 4. Doctors (25)
| # | Name | Department | OPD days | OPD time | Room |
|---|---|---|---|---|---|
| 1 | Dr. Arindam Sen | Cardiology | Mon, Wed, Fri | 10:00–13:00 | A-201 |
| 2 | Dr. Priya Nair | Cardiology | Tue, Thu, Sat | 10:00–14:00 | A-202 |
| 3 | Dr. Rohit Malhotra | Cardiology | Mon–Fri | 14:00–17:00 | A-203 |
| 4 | Dr. Meera Iyer | Orthopedics | Mon, Wed, Fri | 9:00–13:00 | A-301 |
| 5 | Dr. Aditya Verma | Orthopedics | Tue, Thu, Sat | 10:00–14:00 | A-302 |
| 6 | Dr. Sneha Kulkarni | Orthopedics | Mon–Sat | 14:00–17:00 | A-303 |
| 7 | Dr. Rahul Bose | Neurology | Mon, Thu | 10:00–13:00 | B-201 |
| 8 | Dr. Ananya Chatterjee | Neurology | Tue, Wed, Fri, Sat | 11:00–15:00 | B-202 |
| 9 | Dr. Sunita Rao | Pediatrics | Mon–Fri | 9:00–13:00 | B-101 |
| 10 | Dr. Imran Qureshi | Pediatrics | Mon–Sat | 14:00–17:00 | B-102 |
| 11 | Dr. Pooja Banerjee | Pediatrics | Sat | 9:00–13:00 | B-103 |
| 12 | Dr. Kavita Mukherjee | Gynecology & Obstetrics | Mon, Wed, Fri | 10:00–14:00 | C-101 |
| 13 | Dr. Ritu Agarwal | Gynecology & Obstetrics | Tue, Thu, Sat | 10:00–14:00 | C-102 |
| 14 | Dr. Shalini Dutta | Gynecology & Obstetrics | Mon–Fri | 14:00–17:00 | C-103 |
| 15 | Dr. Neha Kapoor | Dermatology | Mon, Wed, Fri | 11:00–15:00 | C-201 |
| 16 | Dr. Karan Mehta | Dermatology | Tue, Thu, Sat | 10:00–13:00 | C-202 |
| 17 | Dr. Vikram Shah | ENT | Mon, Wed, Fri | 10:00–13:00 | C-203 |
| 18 | Dr. Tanya Roy | ENT | Tue, Thu, Sat | 14:00–17:00 | C-204 |
| 19 | Dr. Prakash Das | General Medicine | Mon–Fri | 9:00–13:00 | A-101 |
| 20 | Dr. Fatima Khan | General Medicine | Mon–Sat | 13:00–17:00 | A-102 |
| 21 | Dr. Sourav Pal | General Medicine | Sat | 9:00–13:00 | A-103 |
| 22 | Dr. Farhan Ali | Radiology | Mon–Fri | 9:00–17:00 | B-G01 (reports only) |
| 23 | Dr. Lakshmi Menon | Radiology | Mon–Sat | 12:00–20:00 | B-G02 (reports only) |
| 24 | Dr. Sanjay Ghosh | Emergency & Trauma | Rotating shifts | 24×7 | A-G01 |
| 25 | Dr. Nikhil Joshi | Emergency & Trauma | Rotating shifts | 24×7 | A-G02 |

## 5. Policies (summary — full docs in `data/docs/`)
- **OPD:** get a free OPD ticket at the registration counter (8:00–13:00) with photo ID, or book a slot via helpline/this assistant up to 14 days ahead. Arrive 15 minutes early.
- **Cancellation / rescheduling:** at least 4 hours before the slot; 3 no-shows → online booking blocked for 30 days.
- **Admission (planned):** photo ID, OPD ticket, doctor's admission advice, previous reports, pre-admission tests. Free of cost; bed allotted by availability (general ward, ICU when needed).
- **Admission (emergency):** no documents needed to start treatment; family submits photo ID within 24 hours.
- **Discharge:** advice by 11:00; discharge papers in about 1 hour; free follow-up.
- **Visitors:** max 2 per patient in wards, 1 in ICU; no children under 12 in ICU; visitor pass from reception.
- **Medical records:** apply at records desk with photo ID; free copies in 3 working days.
- **Emergency:** no appointment; triage by severity.
- **Medicines:** free from the hospital pharmacy against a hospital prescription.
- **Lab:** free tests on doctor's prescription; home sample collection not available.
