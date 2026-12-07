# City Care Hospital — Specification (fictional)

> Single source of truth for the project. All docs, the SQLite database and the eval set are generated from this file.
> **Everything here is fictional** — names, phone numbers, addresses, insurers and prices.

## 1. Basic info
| Field | Value |
|---|---|
| Name | City Care Hospital |
| Type | 300-bed multi-specialty hospital |
| Address | 42 Lakeview Road, Sector 5, Newtown, Kolkata 700156 (fictional) |
| Main reception | 033-4000-1000 |
| Emergency (24×7) | 033-4000-1111 |
| Ambulance (24×7) | 033-4000-1122 (national emergency: 112) |
| Appointments helpline | 033-4000-1200 (Mon–Sat, 8:00–20:00) |
| Email | care@citycarehospital.example |
| Website | www.citycarehospital.example |
| Beds | 300 total · 40 ICU · 12 NICU · 20 emergency |
| Parking | Free for 2 hours, then ₹20/hour; basement B1–B2 |

## 2. Timings
| Service | Days | Hours |
|---|---|---|
| OPD (outpatient) | Mon–Sat | 9:00–17:00 (Sunday closed, except Emergency) |
| Emergency & Trauma | All days | 24×7 |
| Pharmacy (ground floor) | All days | 24×7 |
| Lab sample collection | Mon–Sat | 7:00–19:00 · Sunday 7:00–12:00 |
| Radiology (X-ray, CT, MRI) | All days | 8:00–22:00 (emergency scans 24×7) |
| Billing & insurance desk | All days | 8:00–20:00 |
| Visiting hours — general wards | All days | 11:00–13:00 and 17:00–19:00 |
| Visiting hours — ICU | All days | 12:00–12:30 and 18:00–18:30 (1 visitor at a time) |
| Medical records desk | Mon–Fri | 10:00–16:00 |

## 3. Departments (10)
| # | Department | Location | Head of department | Key services |
|---|---|---|---|---|
| 1 | Cardiology | Block A, Floor 2 | Dr. Arindam Sen | ECG, 2D echo, TMT, angiography, angioplasty, pacemaker |
| 2 | Orthopedics | Block A, Floor 3 | Dr. Meera Iyer | Fracture care, joint replacement, arthroscopy, sports injuries |
| 3 | Neurology | Block B, Floor 2 | Dr. Rahul Bose | Stroke care, EEG, epilepsy, headache & migraine clinic |
| 4 | Pediatrics | Block B, Floor 1 | Dr. Sunita Rao | Child OPD, vaccinations, NICU, growth clinic |
| 5 | Gynecology & Obstetrics | Block C, Floor 1 | Dr. Kavita Mukherjee | Antenatal care, normal & C-section delivery, infertility clinic |
| 6 | Dermatology | Block C, Floor 2 | Dr. Neha Kapoor | Skin, hair & nail clinic, allergy tests, laser treatment |
| 7 | ENT | Block C, Floor 2 | Dr. Vikram Shah | Hearing tests, sinus surgery, tonsil surgery |
| 8 | General Medicine | Block A, Floor 1 | Dr. Prakash Das | Fever, diabetes, BP, thyroid, health check-ups |
| 9 | Radiology | Block B, Ground floor | Dr. Farhan Ali | X-ray, ultrasound, CT, MRI, mammography |
| 10 | Emergency & Trauma | Block A, Ground floor | Dr. Sanjay Ghosh | 24×7 emergency, trauma care, ambulance |

## 4. Doctors (25)
| # | Name | Department | OPD days | OPD time | Room | Fee (₹) |
|---|---|---|---|---|---|---|
| 1 | Dr. Arindam Sen | Cardiology | Mon, Wed, Fri | 10:00–13:00 | A-201 | 1200 |
| 2 | Dr. Priya Nair | Cardiology | Tue, Thu, Sat | 10:00–14:00 | A-202 | 1000 |
| 3 | Dr. Rohit Malhotra | Cardiology | Mon–Fri | 14:00–17:00 | A-203 | 900 |
| 4 | Dr. Meera Iyer | Orthopedics | Mon, Wed, Fri | 9:00–13:00 | A-301 | 1100 |
| 5 | Dr. Aditya Verma | Orthopedics | Tue, Thu, Sat | 10:00–14:00 | A-302 | 900 |
| 6 | Dr. Sneha Kulkarni | Orthopedics | Mon–Sat | 14:00–17:00 | A-303 | 800 |
| 7 | Dr. Rahul Bose | Neurology | Mon, Thu | 10:00–13:00 | B-201 | 1200 |
| 8 | Dr. Ananya Chatterjee | Neurology | Tue, Wed, Fri, Sat | 11:00–15:00 | B-202 | 1000 |
| 9 | Dr. Sunita Rao | Pediatrics | Mon–Fri | 9:00–13:00 | B-101 | 800 |
| 10 | Dr. Imran Qureshi | Pediatrics | Mon–Sat | 14:00–17:00 | B-102 | 700 |
| 11 | Dr. Pooja Banerjee | Pediatrics | Sat | 9:00–13:00 | B-103 | 700 |
| 12 | Dr. Kavita Mukherjee | Gynecology & Obstetrics | Mon, Wed, Fri | 10:00–14:00 | C-101 | 1100 |
| 13 | Dr. Ritu Agarwal | Gynecology & Obstetrics | Tue, Thu, Sat | 10:00–14:00 | C-102 | 900 |
| 14 | Dr. Shalini Dutta | Gynecology & Obstetrics | Mon–Fri | 14:00–17:00 | C-103 | 800 |
| 15 | Dr. Neha Kapoor | Dermatology | Mon, Wed, Fri | 11:00–15:00 | C-201 | 900 |
| 16 | Dr. Karan Mehta | Dermatology | Tue, Thu, Sat | 10:00–13:00 | C-202 | 800 |
| 17 | Dr. Vikram Shah | ENT | Mon, Wed, Fri | 10:00–13:00 | C-203 | 900 |
| 18 | Dr. Tanya Roy | ENT | Tue, Thu, Sat | 14:00–17:00 | C-204 | 800 |
| 19 | Dr. Prakash Das | General Medicine | Mon–Fri | 9:00–13:00 | A-101 | 700 |
| 20 | Dr. Fatima Khan | General Medicine | Mon–Sat | 13:00–17:00 | A-102 | 600 |
| 21 | Dr. Sourav Pal | General Medicine | Sat | 9:00–13:00 | A-103 | 600 |
| 22 | Dr. Farhan Ali | Radiology | Mon–Fri | 9:00–17:00 | B-G01 | — (reports only) |
| 23 | Dr. Lakshmi Menon | Radiology | Mon–Sat | 12:00–20:00 | B-G02 | — (reports only) |
| 24 | Dr. Sanjay Ghosh | Emergency & Trauma | Rotating shifts | 24×7 | A-G01 | — (emergency) |
| 25 | Dr. Nikhil Joshi | Emergency & Trauma | Rotating shifts | 24×7 | A-G02 | — (emergency) |

## 5. Insurance tie-ups (fictional insurers)
| Insurer | Cashless? | Notes |
|---|---|---|
| SecureLife Health | Yes | All departments; pre-authorization within 4 hours |
| Suraksha General Insurance | Yes | Planned admissions need 48 h pre-approval |
| MediShield Plus | Yes | OPD not covered; inpatient only |
| HealthFirst Assure | Yes | Includes maternity after 2-year waiting period |
| Govt. Employees Health Scheme (CGHS-like, fictional) | Yes | Valid ID card + referral letter required |
| NovaCare Insurance | No | Reimbursement only — hospital provides itemized bills |

**Cashless process:** show insurance card + photo ID at the billing & insurance desk → hospital sends pre-authorization → approval usually 4–6 hours (emergency: within 1 hour).

## 6. Common prices (seed for `price_list` table)
| Item | Category | Price (₹) |
|---|---|---|
| General Medicine consultation | Consultation | 600–700 |
| Specialist consultation | Consultation | 800–1200 |
| Follow-up visit (within 7 days) | Consultation | Free |
| Emergency registration | Emergency | 500 |
| CBC (complete blood count) | Lab | 350 |
| Lipid profile | Lab | 600 |
| HbA1c | Lab | 550 |
| Thyroid profile (T3, T4, TSH) | Lab | 700 |
| Urine routine | Lab | 200 |
| ECG | Cardiology | 300 |
| 2D Echo | Cardiology | 2500 |
| TMT (treadmill test) | Cardiology | 2000 |
| X-ray (chest) | Radiology | 450 |
| Ultrasound (abdomen) | Radiology | 1500 |
| CT scan (head) | Radiology | 3500 |
| MRI (brain) | Radiology | 7500 |
| MRI (knee) | Radiology | 6500 |
| Mammography | Radiology | 2200 |
| Full body health check-up | Package | 4999 |
| Senior citizen health check-up | Package | 3999 |
| Normal delivery package (2 days) | Maternity | 45000 |
| C-section package (4 days) | Maternity | 85000 |
| General ward bed (per day) | Room | 2500 |
| Semi-private room (per day) | Room | 4500 |
| Private room (per day) | Room | 7000 |
| ICU bed (per day) | Room | 15000 |
| Ambulance (within 10 km) | Ambulance | 1500 |

## 7. Policies (summary — full docs go in `data/docs/`)
- **Appointments:** book via helpline, website or this assistant; up to 14 days in advance; arrive 15 minutes early with photo ID.
- **Cancellation / rescheduling:** free if done at least 4 hours before the slot; no-shows 3 times → online booking blocked for 30 days.
- **Admission:** photo ID, insurance card (if any), doctor's admission advice; advance deposit ₹10,000 (general ward) / ₹25,000 (private room) / ₹50,000 (ICU) unless cashless insurance is approved.
- **Discharge:** discharge advice by 11:00; billing clearance takes 2–3 hours; summary and reports handed over at discharge.
- **Visitors:** max 2 visitors per patient in wards, 1 in ICU; children under 12 not allowed in ICU; visitor pass from reception.
- **Medical records:** request copies at the records desk with photo ID; ready in 3 working days; ₹100 per document set.
- **Emergency:** no appointment needed; patients are seen by severity (triage), not arrival order.
- **Payment:** cash, UPI, cards accepted; no cheques.
