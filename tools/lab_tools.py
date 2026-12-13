"""Day 14: one custom tool for the private lab_reports table.

The SQL agent cannot see lab_reports (it could read every patient's reports).
This tool can only look up the reports of ONE OPD number, with a fixed query.
"""
import sqlite3

from langchain_core.tools import tool

from config import DB_PATH


@tool
def lab_report_status(opd_number: str) -> str:
    """Check whether a patient's lab test reports are ready.

    opd_number: the patient's OPD number, digits only, e.g. "12345".
    """
    opd_number = opd_number.strip()
    if not opd_number.isdigit():
        return "Please give your OPD number (digits only, e.g. 12345)."

    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:   # read-only
        rows = conn.execute(
            "SELECT report_id, test, status FROM lab_reports WHERE opd_number = ?",
            (opd_number,),                                                # ? = no SQL injection
        ).fetchall()

    if not rows:
        return f"No lab reports found for OPD number {opd_number}."
    return "\n".join(f"{report_id}: {test} - {status}" for report_id, test, status in rows)


if __name__ == "__main__":
    # Free test, no LLM: python -m tools.lab_tools
    print(lab_report_status.invoke({"opd_number": "12345"}))
    print(lab_report_status.invoke({"opd_number": "99999"}))
    print(lab_report_status.invoke({"opd_number": "1 OR 1=1"}))
