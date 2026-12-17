"""Day 18: read-only tools for the LangGraph agent.

Each tool runs a fixed, parameterised query (the LLM only fills in the arguments),
so it cannot write to the database or read tables it shouldn't.
"""
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

from config import DB_PATH
from tools.lab_tools import lab_report_status   # Day 14: one OPD number's reports only


def _query(sql: str, params: tuple = ()) -> list[tuple]:
    """Run one SELECT on a read-only connection."""
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        return conn.execute(sql, params).fetchall()


@lru_cache(maxsize=1)
def _retriever():
    """Build the retriever once: loading MiniLM takes seconds."""
    from retrieval.basic import get_retriever   # swap in get_hybrid_retriever() later
    return get_retriever(k=4)


@tool
def search_docs(query: str) -> str:
    """Search the hospital's documents: rules, visiting hours, departments, services, FAQs.
    Use for any question about how the hospital works. query: the question in plain words."""
    docs = _retriever().invoke(query)
    if not docs:
        return "Nothing found in the hospital documents."
    return "\n\n".join(
        f"[{Path(d.metadata.get('source', 'unknown')).name}]\n{d.page_content}" for d in docs
    )


@tool
def find_doctor(department_or_symptom: str, weekday: str = "") -> str:
    """Find doctors by department or by a body part / symptom, e.g. 'Cardiology', 'knee', 'fever'.
    weekday: optional, 'Mon'..'Sat'. Returns name, department, room, OPD hours and OPD days."""
    word = department_or_symptom.strip()
    if not word:
        return "Please give a department or symptom."
    # Whole-word match of each keyword inside the phrase: "knee pain" -> knee,
    # and "ear" does not match inside "heart". Works for multi-word keywords like "chest pain".
    def words(text: str) -> str:              # "X-ray" -> " x ray ", so both sides match the same way
        return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "

    phrase = words(word)
    depts = {dept for kw, dept in _query("SELECT keyword, department FROM department_keywords")
             if words(kw) in phrase}
    depts |= {r[0] for r in _query(
        "SELECT DISTINCT department FROM doctors WHERE department LIKE ?", (f"%{word}%",))}
    if not depts:
        # tools/hospital_tools.py, line 60
        all_depts = ", ".join(r[0] for r in _query("SELECT DISTINCT department FROM doctors ORDER BY 1"))
        return f"The hospital has no '{word}' department. Departments: {all_depts}."

    marks = ",".join("?" * len(depts))
    rows = _query(
        f"""SELECT d.name, d.department, d.room, d.start_time, d.end_time,
                   group_concat(dd.weekday, ',')
            FROM doctors d JOIN doctor_days dd ON dd.doctor_id = d.id
            WHERE d.department IN ({marks})
            GROUP BY d.id ORDER BY d.department, d.name""",
        tuple(depts),
    )
    if weekday.strip():
        day = weekday.strip()[:3].title()
        rows = [r for r in rows if day in r[5].split(",")]
        if not rows:
            return f"No {', '.join(sorted(depts))} doctor has OPD on {day}."
    return "\n".join(
        f"{name} ({dept}), room {room}, {start}-{end}, OPD days {days}"
        for name, dept, room, start, end, days in rows
    )


@tool
def check_slots(doctor_name: str, day: str) -> str:
    """Free appointment slots of one doctor on one date.
    doctor_name: e.g. 'Arindam Sen'. day: YYYY-MM-DD, e.g. '2026-12-18'."""
    name = doctor_name.replace("Dr.", "").strip()
    rows = _query(
        """SELECT d.name, s.time FROM slots s JOIN doctors d ON d.id = s.doctor_id
           WHERE d.name LIKE ? AND s.date = ? AND s.is_booked = 0
           ORDER BY d.name, s.time""",
        (f"%{name}%", day.strip()),
    )
    if not rows:
        return f"No free slots for {doctor_name} on {day}."
    by_doctor: dict[str, list[str]] = {}
    for doc, time in rows:
        by_doctor.setdefault(doc, []).append(time)
    return "\n".join(f"{doc} on {day}: {', '.join(times)}" for doc, times in by_doctor.items())


@tool
def medicine_stock(name: str) -> str:
    """Check whether a medicine is available at the hospital pharmacy. name: e.g. 'paracetamol'."""
    word = name.strip()
    rows = _query("SELECT name, in_stock FROM medicine_stock WHERE name LIKE ? ORDER BY name",
                  (f"%{word}%",))
    if not rows:
        return f"'{word}' is not in our records."
    return "\n".join(f"{n}: {'available' if s else 'not in stock'}" for n, s in rows)


@tool
def bed_vacancy(ward: str = "") -> str:
    """Free beds in the hospital wards: General, ICU, NICU, Emergency.
    ward: optional, e.g. 'ICU'. Leave empty to get every ward."""
    word = ward.strip()
    sql = "SELECT ward, total, occupied FROM beds WHERE {} ORDER BY ward"
    rows = _query(sql.format("ward = ? COLLATE NOCASE"), (word,)) if word else []   # 'icu' must not match NICU
    if not rows:
        rows = _query(sql.format("ward LIKE ?"), (f"%{word}%",))
    if not rows:
        wards = ", ".join(r[0] for r in _query("SELECT ward FROM beds ORDER BY ward"))
        return f"No ward called '{word}'. Wards: {wards}."
    return "\n".join(
        f"{w}: {total - occ} of {total} beds free" + (" (full; ask at the help desk about the waitlist)"
                                                     if total == occ else "")
        for w, total, occ in rows
    )


ALL_TOOLS = [search_docs, find_doctor, check_slots, medicine_stock, bed_vacancy,
             lab_report_status]


if __name__ == "__main__":
    # Free test, no LLM: python -m tools.hospital_tools
    print(find_doctor.invoke({"department_or_symptom": "knee", "weekday": "Wed"}))
    print(check_slots.invoke({"doctor_name": "Dr. Arindam Sen", "day": "2026-12-18"}))
    print(medicine_stock.invoke({"name": "insulin"}))
    print(medicine_stock.invoke({"name": "xyz"}))
    print(bed_vacancy.invoke({}))
    print(bed_vacancy.invoke({"ward": "icu"}))
    print(bed_vacancy.invoke({"ward": "cabin"}))
    print(search_docs.invoke({"query": "visiting hours"})[:300])
