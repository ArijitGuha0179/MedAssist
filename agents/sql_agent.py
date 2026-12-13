
import sqlite3
from datetime import date

from langchain.agents import create_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from sqlalchemy import event

from config import DB_PATH, get_llm
from tools.lab_tools import lab_report_status

ALLOWED_TABLES = ["doctors", "doctor_days", "department_keywords", "slots", "beds",
                  "medicine_stock"]                                # no patient data

SYSTEM_PROMPT = """You are MediAssist for City Care Government Hospital, Kolkata. All services are free.
Answer questions about doctors, appointment slots, beds and medicines using the SQLite database.
Today is {today}.

Steps:
1. List the tables, then read the schema of the tables you need.
2. Write ONE SELECT query and run it with sql_db_query. Never write INSERT, UPDATE or DELETE.
   The sample rows in the schema are only examples, not the full table.
   Always run sql_db_query before answering; never answer from the schema alone.
3. Answer in one or two short sentences, using only what the query returned.

Departments (read from the database): {departments}.

How to use the tables:
- Patient words -> department: if the patient names a body part, symptom or test instead of a
  department, look it up first: SELECT department FROM department_keywords WHERE keyword IN (...).
- A doctor's OPD weekdays are in doctor_days (one row per day, weekday is 'Mon'..'Sat'): join it
  for any "which day" or "on Wednesday" question, and use start_time/end_time for "morning"/"afternoon".
  Don't turn a weekday name into a date yourself; use slots only for a specific date or "next free slot".
- slots: is_booked = 0 means the slot is free. Dates are YYYY-MM-DD.
- beds: free beds = total - occupied.
- medicine_stock: in_stock = 1 means available.
- Names (medicines, doctors) have variants: match them with LIKE '%word%', and list every row that matches.
- An empty result means "not found in our records", not "out of stock" or "no".

Lab reports are NOT in the database tables you can query. For a lab report question,
call the lab_report_status tool with the patient's OPD number. If they did not give one, ask for it.
If the database has no answer, say so. Never invent names, times or numbers."""


def only_allowed_tables(action, table, column, db_name, trigger):
    """SQLite authorizer: refuse to read any table outside ALLOWED_TABLES.

    include_tables only hides tables from list_tables/schema; sql_db_query can still
    run SELECT * FROM lab_reports. This check runs inside SQLite, so it blocks every
    query (subqueries and joins included), whatever SQL the LLM writes.
    """
    if (action == sqlite3.SQLITE_READ and table not in ALLOWED_TABLES
            and not table.startswith("sqlite_")):      # sqlite_* = SQLite's own internal tables
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def build_sql_agent():
    """Create the agent (one call to the setup, no LLM call yet)."""
    llm = get_llm()
    db = SQLDatabase.from_uri(
        f"sqlite:///file:{DB_PATH}?mode=ro&uri=true",   # read-only connection
        include_tables=ALLOWED_TABLES,
        sample_rows_in_table_info=2,                    # shorter schema = fewer tokens
    )

    @event.listens_for(db._engine, "connect")          # every new connection gets the guard
    def add_table_guard(dbapi_conn, _):
        dbapi_conn.set_authorizer(only_allowed_tables)

    db._engine.dispose()                               # drop connections opened before the guard

    # Build the prompt from the data, so a new department appears without editing the prompt.
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        departments = [r[0] for r in conn.execute("SELECT DISTINCT department FROM doctors ORDER BY 1")]

    tools = SQLDatabaseToolkit(db=db, llm=llm).get_tools() + [lab_report_status]
    return create_agent(
        llm,
        tools,
        system_prompt=SYSTEM_PROMPT.format(today=date.today().strftime("%A, %Y-%m-%d"),   # "Sunday, 2026-12-13"
                                           departments=", ".join(departments)),
    )


def ask_sql_agent(agent, question: str) -> str:
    """Send one question to the agent and return its final answer."""
    result = agent.invoke({"messages": [("user", question)]})
    return result["messages"][-1].content


if __name__ == "__main__":
    agent = build_sql_agent()
    question = "How many ICU beds are free?"
    result = agent.invoke({"messages": [("user", question)]})
    for message in result["messages"]:          # shows each tool call and its result
        message.pretty_print()
