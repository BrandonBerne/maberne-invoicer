import os
import re
import csv
import io
import json
import hmac
import time
import secrets
import sqlite3
import smtplib
import asyncio
import logging
import base64
from pathlib import Path
from collections import defaultdict
from contextlib import closing, asynccontextmanager
from datetime import datetime, timedelta
from email.message import EmailMessage
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Header, UploadFile, File, Form, Query, Request, Response
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from openai import OpenAI
from jinja2 import Environment, FileSystemLoader, select_autoescape
from weasyprint import HTML

# Disable OpenAPI docs in production
async def _cleanup_in_memory_stores():
    while True:
        await asyncio.sleep(3600)
        now = time.time()
        expired = [tok for tok, exp in list(_sessions.items()) if exp < now]
        for tok in expired:
            _sessions.pop(tok, None)
        empty_ips = [ip for ip, ts in list(_failed_logins.items()) if not ts]
        for ip in empty_ips:
            _failed_logins.pop(ip, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_cleanup_in_memory_stores())
    try:
        yield
    finally:
        task.cancel()


logger = logging.getLogger("maberne_invoicer")

app = FastAPI(
    title="M.A. Berne Construction Invoicer",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

DB_PATH = "/app/data/invoices.db"
PDF_DIR = "/app/data/pdfs"
os.makedirs(PDF_DIR, exist_ok=True)

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:1234/v1"),
    api_key=os.getenv("LLM_API_KEY", "lm-studio"),
    timeout=45.0,
    max_retries=1,
)
MODEL_NAME = os.getenv("LLM_MODEL", "gemma-4-26b-a4b-it-heretic-apex")
COMPANY_NAME = os.getenv("COMPANY_NAME", "M.A. Berne Construction")
COMPANY_PHONE = os.getenv("COMPANY_PHONE", "(555) 010-0199")
DEFAULT_RATE = float(os.getenv("DEFAULT_HOURLY_RATE", "55.00"))
DEFAULT_PAYMENT_TERMS = os.getenv("DEFAULT_PAYMENT_TERMS", "Net 15").strip()

# Auth & secrets
APP_PIN = os.getenv("APP_PIN", "").strip()
CRON_SECRET = os.getenv("CRON_SECRET", "").strip()
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip()
SESSION_COOKIE = "maberne_session"
SESSION_TTL = 60 * 60 * 24 * 7  # 7 days
_sessions: dict[str, float] = {}
_failed_logins: dict[str, list[float]] = defaultdict(list)

# Optional Gmail SMTP settings
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "").strip()
SMTP_PASS = os.getenv("SMTP_PASS", "").replace(" ", "").strip()
DEFAULT_CUSTOMER_EMAIL = os.getenv("DEFAULT_CUSTOMER_EMAIL", "").strip()
COPY_EMAIL = os.getenv("COPY_EMAIL", "").strip()

MAX_RECEIPT_BYTES = 8 * 1024 * 1024  # 8 MB

ALLOWED_TRANSITIONS = {
    "DRAFT": {"APPROVED", "VOID"},
    "ESTIMATE": {"SENT", "CONVERTED", "VOID"},
    "SENT": {"CONVERTED", "VOID"},
    "APPROVED": {"PAID", "VOID"},
    "PAID": set(),
    "CONVERTED": set(),
    "VOID": set(),
}

# Enable Jinja2 autoescape (S1)
jinja_env = Environment(
    loader=FileSystemLoader("/app/templates"),
    autoescape=select_autoescape(["html", "xml"]),
)


def block_all_fetches(url: str):
    """Prevent WeasyPrint from reading local files or making network requests (S1)."""
    raise ValueError(f"External/local URL fetch blocked: {url}")


def get_db():
    """Always close SQLite connections and enable WAL mode (B10)."""
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return closing(conn)


def csv_safe(val) -> str:
    """Neutralize CSV formula injection (S11)."""
    s = str(val if val is not None else "")
    return f"'{s}" if s and s[0] in ("=", "+", "-", "@", "\t", "\r") else s


def check_pin_value(pin: str) -> bool:
    if not APP_PIN:
        return False
    return hmac.compare_digest((pin or "").strip(), APP_PIN)


def check_rate_limit(client_ip: str):
    now = time.time()
    recent = [t for t in _failed_logins[client_ip] if now - t < 300]
    _failed_logins[client_ip] = recent
    if len(recent) >= 5:
        raise HTTPException(status_code=429, detail="Too many failed login attempts. Try again in 5 minutes.")


def require_auth(request: Request, x_app_pin: Optional[str] = Header(None)):
    """Accept valid HttpOnly session cookie or X-App-Pin header (S4, S5)."""
    token = request.cookies.get(SESSION_COOKIE)
    if token and _sessions.get(token, 0) > time.time():
        return
    if x_app_pin and check_pin_value(x_app_pin):
        return
    raise HTTPException(status_code=401, detail="Unauthorized. Please log in.")


def is_valid_email(email: str) -> bool:
    e = (email or "").strip()
    if not e or "@" not in e:
        return False
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in e):
        return False
    if e.lower() == "customername@gmail.com":
        return False
    local, _, domain = e.partition("@")
    return bool(local and domain and "." in domain)


def parse_terms_days(terms: str) -> int:
    t = (terms or "").strip().lower()
    if "receipt" in t or "upon receipt" in t or t == "due on receipt":
        return 0
    m = re.search(r"net\s*(\d+)", t)
    if m:
        return int(m.group(1))
    return 15


def calc_due_date(base_date_str: str, payment_terms: str) -> str:
    try:
        base_dt = datetime.strptime(base_date_str, "%m/%d/%Y")
    except ValueError:
        base_dt = datetime.now()
    days = parse_terms_days(payment_terms)
    return (base_dt + timedelta(days=days)).strftime("%m/%d/%Y")


def init_db():
    with get_db() as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS clients (
                    name TEXT PRIMARY KEY,
                    hourly_rate REAL NOT NULL,
                    email TEXT,
                    phone TEXT,
                    default_address TEXT
                )
            """)
            client_cols = [row[1] for row in conn.execute("PRAGMA table_info(clients)").fetchall()]
            for col, col_type in [
                ("email", "TEXT"),
                ("phone", "TEXT"),
                ("default_address", "TEXT"),
            ]:
                if col not in client_cols:
                    conn.execute(f"ALTER TABLE clients ADD COLUMN {col} {col_type}")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS invoices (
                    invoice_num TEXT PRIMARY KEY,
                    inv_year INTEGER,
                    inv_seq INTEGER,
                    client_name TEXT,
                    job_site TEXT,
                    total REAL,
                    status TEXT,
                    pdf_path TEXT,
                    payload_json TEXT,
                    created_at TEXT,
                    customer_email TEXT,
                    due_date TEXT,
                    paid_date TEXT,
                    payment_method TEXT,
                    deposit_paid REAL DEFAULT 0.0,
                    payment_terms TEXT,
                    last_reminded_at TEXT,
                    reminder_count INTEGER DEFAULT 0
                )
            """)
            inv_cols = [row[1] for row in conn.execute("PRAGMA table_info(invoices)").fetchall()]
            migrations = [
                ("inv_year", "INTEGER"),
                ("inv_seq", "INTEGER"),
                ("customer_email", "TEXT"),
                ("due_date", "TEXT"),
                ("paid_date", "TEXT"),
                ("payment_method", "TEXT"),
                ("deposit_paid", "REAL DEFAULT 0.0"),
                ("payment_terms", "TEXT"),
                ("last_reminded_at", "TEXT"),
                ("reminder_count", "INTEGER DEFAULT 0"),
            ]
            for col, col_type in migrations:
                if col not in inv_cols:
                    conn.execute(f"ALTER TABLE invoices ADD COLUMN {col} {col_type}")


init_db()


def get_next_invoice_id(conn: sqlite3.Connection, is_estimate: bool = False) -> tuple[str, int, int]:
    """Allocate next invoice/estimate ID inside caller's transaction (B5)."""
    now = datetime.now()
    date_prefix = now.strftime("%m/%d/%Y")
    year = now.year
    if is_estimate:
        row = conn.execute(
            "SELECT MAX(inv_seq) FROM invoices WHERE inv_year = ? AND invoice_num LIKE 'EST-%'",
            (year,),
        ).fetchone()
        next_seq = (row[0] or 0) + 1
        return f"EST-{date_prefix}-{next_seq:02d}", year, next_seq
    else:
        row = conn.execute(
            "SELECT MAX(inv_seq) FROM invoices WHERE inv_year = ? AND invoice_num NOT LIKE 'EST-%'",
            (year,),
        ).fetchone()
        next_seq = (row[0] or 0) + 1
        return f"{date_prefix}-{next_seq:02d}", year, next_seq


def get_client_info(client_name: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT name, hourly_rate, email, phone, default_address FROM clients WHERE LOWER(name) = LOWER(?)",
            (client_name,),
        ).fetchone()
    if row:
        return {
            "name": row[0],
            "hourly_rate": row[1],
            "email": row[2] or "",
            "phone": row[3] or "",
            "default_address": row[4] or "",
        }
    return {"name": client_name, "hourly_rate": DEFAULT_RATE, "email": "", "phone": "", "default_address": ""}


def upsert_client(
    name: str,
    hourly_rate: Optional[float] = None,
    email: Optional[str] = None,
    phone: Optional[str] = None,
    default_address: Optional[str] = None,
    update_rate_if_exists: bool = False,
):
    clean_name = (name or "").strip()
    if not clean_name or clean_name.lower() == "customer":
        return
    existing = get_client_info(clean_name)
    canonical_name = existing["name"] if existing["email"] or existing["default_address"] else clean_name
    rate = float(hourly_rate) if (hourly_rate is not None and (update_rate_if_exists or not existing["email"])) else float(existing["hourly_rate"] or DEFAULT_RATE)
    new_email = (email or "").strip() if is_valid_email(email or "") else existing["email"]
    new_phone = (phone or "").strip() or existing["phone"]
    new_addr = (default_address or "").strip()
    if new_addr.lower() == "unspecified job site":
        new_addr = ""
    new_addr = new_addr or existing["default_address"]
    with get_db() as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO clients (name, hourly_rate, email, phone, default_address)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    hourly_rate = CASE WHEN ? THEN excluded.hourly_rate ELSE clients.hourly_rate END,
                    email = CASE WHEN excluded.email != '' THEN excluded.email ELSE clients.email END,
                    phone = CASE WHEN excluded.phone != '' THEN excluded.phone ELSE clients.phone END,
                    default_address = CASE WHEN excluded.default_address != '' THEN excluded.default_address ELSE clients.default_address END
                """,
                (canonical_name, rate, new_email, new_phone, new_addr, 1 if update_rate_if_exists else 0),
            )


def render_and_save_pdf(
    inv_num: str,
    date_str: str,
    data: dict,
    rate: float,
    labor_total: float,
    grand_total: float,
    status: str = "DRAFT",
    due_date: str = "",
    deposit_paid: float = 0.0,
    payment_terms: str = "",
    paid_date: str = "",
    payment_method: str = "",
) -> str:
    template = jinja_env.get_template("invoice.html")
    is_estimate = status in ("ESTIMATE", "SENT", "CONVERTED") or str(inv_num).startswith("EST-")
    doc_type = "ESTIMATE" if is_estimate else "INVOICE"
    balance_due = max(round(grand_total - float(deposit_paid or 0.0), 2), 0.0)
    terms_label = payment_terms or DEFAULT_PAYMENT_TERMS

    html_out = template.render(
        company_name=COMPANY_NAME,
        company_phone=COMPANY_PHONE,
        doc_type=doc_type,
        is_estimate=is_estimate,
        status=status,
        invoice_num=inv_num,
        date_str=date_str,
        due_date=due_date,
        payment_terms=terms_label,
        client_name=data["client_name"],
        job_site=data["job_site"],
        labor_hours=data.get("labor_hours", 0.0),
        hourly_rate=rate,
        labor_total=labor_total,
        expenses=data.get("materials_or_expenses", []),
        subtotal=grand_total,
        deposit_paid=float(deposit_paid or 0.0),
        balance_due=balance_due,
        grand_total=grand_total,
        paid_date=paid_date,
        payment_method=payment_method,
    )
    safe_inv = re.sub(r"[^a-zA-Z0-9_-]", "_", str(inv_num))
    prefix = "Estimate" if is_estimate else "Invoice"
    pdf_path = os.path.join(PDF_DIR, f"{prefix}_{safe_inv}.pdf")
    HTML(string=html_out, url_fetcher=block_all_fetches).write_pdf(pdf_path)
    return pdf_path


def send_invoice_email(
    to_email: str,
    inv_num: str,
    client_name: str,
    balance_due: float,
    pdf_path: str,
    is_estimate: bool = False,
    is_reminder: bool = False,
    due_date: str = "",
) -> str:
    if not SMTP_USER or not SMTP_PASS:
        raise RuntimeError("SMTP is not configured (missing SMTP_USER or SMTP_PASS in .env).")
    if not is_valid_email(to_email):
        raise ValueError("A valid customer email address is required before sending.")

    doc_label = "Estimate" if is_estimate else "Invoice"
    msg = EmailMessage()
    if is_reminder:
        msg["Subject"] = f"Friendly Reminder: {COMPANY_NAME} — Invoice #{inv_num} ({client_name})"
        due_note = f" (due {due_date})" if due_date else ""
        body = (
            f"Hello {client_name},\n\n"
            f"This is a friendly reminder that Invoice #{inv_num} from {COMPANY_NAME}{due_note} "
            f"still has a remaining balance of ${balance_due:.2f}.\n\n"
            f"A copy of the invoice is attached for your convenience. Please let us know if you have any questions "
            f"or if payment has already been sent.\n\n"
            f"Thank you for your business!\n"
            f"{COMPANY_NAME}\n"
            f"{COMPANY_PHONE}\n"
        )
    else:
        msg["Subject"] = f"{COMPANY_NAME} — {doc_label} #{inv_num} ({client_name})"
        body = (
            f"Hello {client_name},\n\n"
            f"Please find attached {doc_label} #{inv_num} from {COMPANY_NAME} for ${balance_due:.2f}.\n\n"
            f"Thank you for your business!\n"
            f"{COMPANY_NAME}\n"
            f"{COMPANY_PHONE}\n"
        )

    msg["From"] = SMTP_USER
    msg["To"] = to_email
    if COPY_EMAIL and is_valid_email(COPY_EMAIL):
        msg["Cc"] = COPY_EMAIL
    msg.set_content(body)

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    msg.add_attachment(
        pdf_bytes,
        maintype="application",
        subtype="pdf",
        filename=os.path.basename(pdf_path),
    )

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASS)
        server.send_message(msg)

    cc_note = f" (CC: {COPY_EMAIL})" if (COPY_EMAIL and is_valid_email(COPY_EMAIL)) else ""
    action = "Reminder emailed" if is_reminder else f"{doc_label} emailed"
    return f"{action} to {to_email}{cc_note}!"


def parse_json_object(raw_text: str) -> dict:
    match = re.search(r"\{[\s\S]*\}", raw_text)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return json.loads(match.group(0))


def extract_with_llm(system_prompt: str, user_text: str, image_bytes: Optional[bytes] = None, image_mime: str = "image/jpeg") -> dict:
    user_content = user_text
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        user_content = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
        ]

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail="LLM service temporarily unavailable.")

    raw_json = (completion.choices[0].message.content or "").strip()
    return parse_json_object(raw_json)


class LineItem(BaseModel):
    description: str = Field(..., min_length=1, max_length=200)
    amount: float = Field(..., ge=0.0, le=1_000_000.0, allow_inf_nan=False)


class ExtractedInvoice(BaseModel):
    client_name: Optional[str] = Field("Customer", max_length=120)
    job_site: Optional[str] = Field("Unspecified Job Site", max_length=200)
    labor_hours: Optional[float] = Field(0.0, ge=0.0, le=1000.0, allow_inf_nan=False)
    hourly_rate: Optional[float] = Field(None, ge=0.0, le=2000.0, allow_inf_nan=False)
    materials_or_expenses: List[LineItem] = Field(default_factory=list, max_length=100)


class IncomingMessage(BaseModel):
    sender: str
    text: str


class EditRequest(BaseModel):
    invoice_num: Optional[str] = None
    text: str


class ApproveRequest(BaseModel):
    invoice_num: Optional[str] = None
    customer_email: Optional[str] = None
    payment_terms: Optional[str] = None


class MarkPaidRequest(BaseModel):
    invoice_num: str
    payment_method: str = "Check"
    paid_date: Optional[str] = None


class DepositRequest(BaseModel):
    invoice_num: str
    deposit_paid: float = Field(..., ge=0.0, le=10_000_000.0, allow_inf_nan=False)
    payment_terms: Optional[str] = None


class ReminderRequest(BaseModel):
    invoice_num: str
    customer_email: Optional[str] = None


class ClientSaveRequest(BaseModel):
    name: str
    hourly_rate: Optional[float] = Field(None, ge=0.0, le=2000.0, allow_inf_nan=False)
    email: Optional[str] = None
    phone: Optional[str] = None
    default_address: Optional[str] = None


def normalize_invoice(data: ExtractedInvoice) -> dict:
    job_site = (data.job_site or "").strip() or "Unspecified Job Site"
    client_name = (data.client_name or "").strip() or (job_site if job_site != "Unspecified Job Site" else "Customer")
    labor_hours = float(data.labor_hours or 0.0)
    return {
        "client_name": client_name,
        "job_site": job_site,
        "labor_hours": labor_hours,
        "hourly_rate": data.hourly_rate,
        "materials_or_expenses": [item.model_dump() for item in (data.materials_or_expenses or [])],
    }


def format_summary(
    inv_num: str,
    data: dict,
    rate: float,
    labor_total: float,
    grand_total: float,
    prefix: str = "Draft",
    deposit_paid: float = 0.0,
    due_date: str = "",
    payment_terms: str = "",
) -> str:
    expense_lines = "\n".join(f"- {e['description']}: ${e['amount']:.2f}" for e in data.get("materials_or_expenses", []))
    balance_due = max(round(grand_total - float(deposit_paid or 0.0), 2), 0.0)
    lines = [
        f"{prefix} #{inv_num} — {data['client_name']} ({data['job_site']})",
        f"- Labor: {data.get('labor_hours', 0.0)} hrs @ ${rate:.2f}/hr = ${labor_total:.2f}",
    ]
    if expense_lines:
        lines.append(expense_lines)
    lines.append(f"Subtotal: ${grand_total:.2f}")
    if deposit_paid and float(deposit_paid) > 0:
        lines.append(f"Deposit / Paid: -${float(deposit_paid):.2f}")
        lines.append(f"Balance Due: ${balance_due:.2f}")
    else:
        lines.append(f"Total: ${grand_total:.2f}")
    if payment_terms:
        due_part = f" (Due: {due_date})" if due_date else ""
        lines.append(f"Terms: {payment_terms}{due_part}")
    return "\n".join(lines)


def create_draft_from_text_or_image(
    text_clean: str,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
    as_estimate: bool = False,
    customer_email: Optional[str] = None,
    payment_terms: Optional[str] = None,
    deposit_paid: float = 0.0,
):
    system_prompt = (
        "You are an invoicing data extractor. Output raw JSON only, no markdown fences.\n"
        'Schema: {"client_name": "string or null", "job_site": "string or null", '
        '"labor_hours": number, "hourly_rate": number or null, '
        '"materials_or_expenses": [{"description": "string", "amount": number}]}\n'
        'If voice-to-text transcribed a dollar amount like "$10.33" as "10:33", convert it to 10.33. '
        "If quantities are given, multiply quantity * unit price."
    )
    user_msg = text_clean
    if image_bytes:
        user_msg += "\nAlso read the attached receipt image and add the materials/store total (or key items) to materials_or_expenses."

    try:
        raw_data = ExtractedInvoice(**extract_with_llm(system_prompt, user_msg, image_bytes=image_bytes, image_mime=image_mime))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse invoice details: {type(e).__name__}")

    data_dict = normalize_invoice(raw_data)
    client_info = get_client_info(data_dict["client_name"])
    rate = float(data_dict["hourly_rate"]) if data_dict["hourly_rate"] is not None else float(client_info["hourly_rate"])
    data_dict["hourly_rate"] = rate
    labor_total = round(data_dict["labor_hours"] * rate, 2)
    expenses_total = round(sum(item["amount"] for item in data_dict["materials_or_expenses"]), 2)
    grand_total = round(labor_total + expenses_total, 2)

    dep = round(min(max(float(deposit_paid or 0.0), 0.0), grand_total), 2)
    date_str = datetime.now().strftime("%m/%d/%Y")
    terms_label = (payment_terms or DEFAULT_PAYMENT_TERMS).strip()
    due_date = calc_due_date(date_str, terms_label)
    status = "ESTIMATE" if as_estimate else "DRAFT"
    target_email = (customer_email or client_info["email"] or DEFAULT_CUSTOMER_EMAIL).strip()

    upsert_client(
        name=data_dict["client_name"],
        hourly_rate=rate,
        email=target_email if is_valid_email(target_email) else None,
        default_address=data_dict["job_site"],
        update_rate_if_exists=False,
    )

    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        inv_num, inv_year, inv_seq = get_next_invoice_id(conn, is_estimate=as_estimate)
        pdf_path = render_and_save_pdf(
            inv_num, date_str, data_dict, rate, labor_total, grand_total,
            status=status, due_date=due_date, deposit_paid=dep, payment_terms=terms_label,
        )
        conn.execute(
            """
            INSERT INTO invoices (
                invoice_num, inv_year, inv_seq, client_name, job_site, total,
                status, pdf_path, payload_json, created_at, customer_email,
                due_date, deposit_paid, payment_terms, reminder_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                inv_num, inv_year, inv_seq, data_dict["client_name"], data_dict["job_site"],
                grand_total, status, pdf_path, json.dumps(data_dict), date_str,
                target_email, due_date, dep, terms_label,
            ),
        )
        conn.commit()

    prefix = "Estimate" if as_estimate else "Draft Invoice"
    summary = format_summary(
        inv_num, data_dict, rate, labor_total, grand_total,
        prefix=prefix, deposit_paid=dep, due_date=due_date, payment_terms=terms_label,
    )
    return {
        "reply": f"{summary}\n\nReply YES to approve, or EDIT <changes>.",
        "summary": summary,
        "invoice_num": inv_num,
        "total": grand_total,
        "deposit_paid": dep,
        "balance_due": max(round(grand_total - dep, 2), 0.0),
        "customer_email": target_email,
        "due_date": due_date,
        "payment_terms": terms_label,
        "pdf_filename": os.path.basename(pdf_path),
        "pdf_path": pdf_path,
        "status": status,
    }


def edit_invoice(edit_text: str, invoice_num: Optional[str] = None):
    with get_db() as conn:
        if invoice_num:
            row = conn.execute(
                """
                SELECT invoice_num, payload_json, created_at, status, customer_email,
                       due_date, deposit_paid, payment_terms, paid_date, payment_method
                FROM invoices WHERE invoice_num = ?
                """,
                (str(invoice_num),),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT invoice_num, payload_json, created_at, status, customer_email,
                       due_date, deposit_paid, payment_terms, paid_date, payment_method
                FROM invoices WHERE status IN ('DRAFT', 'ESTIMATE')
                ORDER BY rowid DESC LIMIT 1
                """
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Invoice not found to edit.")
        inv_num, old_json, date_str, current_status, cust_email, due_date, dep_paid, terms_label, paid_date, pay_method = row

    if current_status not in ("DRAFT", "ESTIMATE"):
        raise HTTPException(status_code=400, detail=f"Cannot edit a {current_status} document. Only DRAFT or ESTIMATE can be edited.")

    system_prompt = (
        "You update an existing construction invoice JSON using the user's correction. "
        "Output raw JSON only, no markdown fences.\n"
        'Schema: {"client_name": "string or null", "job_site": "string or null", '
        '"labor_hours": number, "hourly_rate": number or null, '
        '"materials_or_expenses": [{"description": "string", "amount": number}]}'
    )
    user_msg = f"Existing JSON: {old_json}\nCorrection: {edit_text}"
    try:
        raw_updated = ExtractedInvoice(**extract_with_llm(system_prompt, user_msg))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not apply edit: {type(e).__name__}")

    data_dict = normalize_invoice(raw_updated)
    client_info = get_client_info(data_dict["client_name"])
    rate = float(data_dict["hourly_rate"]) if data_dict["hourly_rate"] is not None else float(client_info["hourly_rate"])
    data_dict["hourly_rate"] = rate
    labor_total = round(data_dict["labor_hours"] * rate, 2)
    expenses_total = round(sum(item["amount"] for item in data_dict["materials_or_expenses"]), 2)
    grand_total = round(labor_total + expenses_total, 2)
    dep = min(float(dep_paid or 0.0), grand_total)
    terms = terms_label or DEFAULT_PAYMENT_TERMS
    due = due_date or calc_due_date(date_str, terms)

    pdf_path = render_and_save_pdf(
        inv_num, date_str, data_dict, rate, labor_total, grand_total,
        status=current_status, due_date=due, deposit_paid=dep,
        payment_terms=terms, paid_date=paid_date or "", payment_method=pay_method or "",
    )

    with get_db() as conn:
        with conn:
            conn.execute(
                "UPDATE invoices SET client_name=?, job_site=?, total=?, deposit_paid=?, pdf_path=?, payload_json=? WHERE invoice_num=?",
                (data_dict["client_name"], data_dict["job_site"], grand_total, dep, pdf_path, json.dumps(data_dict), inv_num),
            )

    prefix = f"Updated {current_status.title()}"
    summary = format_summary(
        inv_num, data_dict, rate, labor_total, grand_total,
        prefix=prefix, deposit_paid=dep, due_date=due, payment_terms=terms,
    )
    return {
        "reply": f"{summary}\n\nReply YES to approve, or EDIT <changes>.",
        "summary": summary,
        "invoice_num": inv_num,
        "total": grand_total,
        "deposit_paid": dep,
        "balance_due": max(round(grand_total - dep, 2), 0.0),
        "customer_email": cust_email or "",
        "due_date": due,
        "payment_terms": terms,
        "pdf_filename": os.path.basename(pdf_path),
        "pdf_path": pdf_path,
        "status": current_status,
    }


def approve_invoice(invoice_num: Optional[str] = None, customer_email: Optional[str] = None, payment_terms: Optional[str] = None):
    with get_db() as conn:
        if invoice_num:
            row = conn.execute(
                """
                SELECT invoice_num, client_name, total, pdf_path, payload_json, created_at,
                       status, customer_email, due_date, deposit_paid, payment_terms
                FROM invoices WHERE invoice_num = ?
                """,
                (str(invoice_num),),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT invoice_num, client_name, total, pdf_path, payload_json, created_at,
                       status, customer_email, due_date, deposit_paid, payment_terms
                FROM invoices WHERE status IN ('DRAFT', 'ESTIMATE')
                ORDER BY rowid DESC LIMIT 1
                """
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="No draft or estimate found to approve.")
        inv_num, c_name, total, pdf_path, payload_json, created_at, current_status, old_email, due_date, dep_paid, old_terms = row

    is_est = current_status in ("ESTIMATE", "SENT") or str(inv_num).startswith("EST-")
    new_status = "SENT" if is_est else "APPROVED"
    terms = (payment_terms or old_terms or DEFAULT_PAYMENT_TERMS).strip()
    today_str = datetime.now().strftime("%m/%d/%Y")
    due = calc_due_date(today_str, terms)
    target_email = (customer_email or old_email or "").strip()
    if not is_valid_email(target_email):
        raise HTTPException(status_code=400, detail="Please enter a valid customer email address before approving and sending.")

    dep = float(dep_paid or 0.0)
    balance_due = max(round(float(total) - dep, 2), 0.0)
    data_dict = json.loads(payload_json) if payload_json else {"client_name": c_name, "job_site": "", "labor_hours": 0.0, "materials_or_expenses": []}
    rate = float(data_dict.get("hourly_rate") if data_dict.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
    data_dict["hourly_rate"] = rate
    labor_total = round(float(data_dict.get("labor_hours", 0.0)) * rate, 2)

    pdf_path = render_and_save_pdf(
        inv_num, created_at, data_dict, rate, labor_total, float(total),
        status=new_status, due_date=due, deposit_paid=dep, payment_terms=terms,
    )

    try:
        email_status = send_invoice_email(target_email, inv_num, c_name, balance_due, pdf_path, is_estimate=is_est, due_date=due)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Email failed to send; status left unchanged. ({e})")

    with get_db() as conn:
        with conn:
            conn.execute(
                "UPDATE invoices SET status=?, customer_email=?, due_date=?, payment_terms=?, pdf_path=?, payload_json=? WHERE invoice_num=?",
                (new_status, target_email, due, terms, pdf_path, json.dumps(data_dict), inv_num),
            )

    upsert_client(name=c_name, email=target_email, update_rate_if_exists=False)
    label = "Estimate" if is_est else "Invoice"
    return {
        "reply": f"{label} #{inv_num} for {c_name} (${balance_due:.2f} due) — {email_status}",
        "invoice_num": inv_num,
        "total": float(total),
        "deposit_paid": dep,
        "balance_due": balance_due,
        "customer_email": target_email,
        "due_date": due,
        "payment_terms": terms,
        "pdf_filename": os.path.basename(pdf_path),
        "pdf_path": pdf_path,
        "email_status": email_status,
        "status": new_status,
    }


def is_invoice_overdue(status: str, due_date_str: Optional[str]) -> bool:
    if status != "APPROVED" or not due_date_str:
        return False
    try:
        due_dt = datetime.strptime(due_date_str, "%m/%d/%Y").date()
        return datetime.now().date() > due_dt
    except ValueError:
        return False


def days_overdue(due_date_str: Optional[str]) -> int:
    if not due_date_str:
        return 0
    try:
        due_dt = datetime.strptime(due_date_str, "%m/%d/%Y").date()
        return (datetime.now().date() - due_dt).days
    except ValueError:
        return 0


# ---------------- API ENDPOINTS ----------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/login")
def api_login(request: Request, response: Response, pin: str = Form(...)):
    ip = request.client.host if request.client else "unknown"
    check_rate_limit(ip)
    if not check_pin_value(pin):
        _failed_logins[ip].append(time.time())
        raise HTTPException(status_code=401, detail="Invalid PIN.")
    _failed_logins.pop(ip, None)
    token = secrets.token_urlsafe(32)
    _sessions[token] = time.time() + SESSION_TTL
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        secure=True,
        samesite="strict",
        max_age=SESSION_TTL,
    )
    return {"status": "ok"}


@app.post("/api/logout")
def api_logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        _sessions.pop(token, None)
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "ok"}


@app.get("/api/clients")
def api_list_clients(request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        rows = conn.execute(
            "SELECT name, hourly_rate, email, phone, default_address FROM clients ORDER BY LOWER(name) ASC"
        ).fetchall()
    return [
        {
            "name": r[0],
            "hourly_rate": r[1],
            "email": r[2] or "",
            "phone": r[3] or "",
            "default_address": r[4] or "",
        }
        for r in rows
    ]


@app.post("/api/clients")
def api_save_client(body: ClientSaveRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    upsert_client(
        name=body.name,
        hourly_rate=body.hourly_rate,
        email=body.email,
        phone=body.phone,
        default_address=body.default_address,
        update_rate_if_exists=True,
    )
    return {"status": "saved", "client": get_client_info(body.name)}


@app.get("/api/summary")
def api_summary(request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    current_year = datetime.now().year
    paid_ytd = 0.0
    outstanding = 0.0
    overdue = 0.0
    expenses_ytd = 0.0
    overdue_count = 0

    with get_db() as conn:
        rows = conn.execute(
            "SELECT total, status, deposit_paid, due_date, payload_json, inv_year FROM invoices"
        ).fetchall()

    for total, status, dep_paid, due_date, payload_json, inv_year in rows:
        if status == "VOID":
            continue
        total_f = float(total or 0.0)
        dep_f = float(dep_paid or 0.0)
        bal = max(round(total_f - dep_f, 2), 0.0)

        if inv_year == current_year and status in ("APPROVED", "PAID"):
            try:
                p = json.loads(payload_json) if payload_json else {}
                expenses_ytd += sum(float(i.get("amount", 0.0)) for i in p.get("materials_or_expenses", []))
            except Exception:
                pass

        if status == "PAID":
            if inv_year == current_year:
                paid_ytd += total_f
        elif status == "APPROVED":
            if inv_year == current_year:
                paid_ytd += dep_f
            outstanding += bal
            if is_invoice_overdue(status, due_date):
                overdue += bal
                overdue_count += 1

    return {
        "year": current_year,
        "paid_ytd": round(paid_ytd, 2),
        "outstanding": round(outstanding, 2),
        "overdue": round(overdue, 2),
        "overdue_count": overdue_count,
        "expenses_ytd": round(expenses_ytd, 2),
    }


@app.post("/api/draft")
async def api_draft(
    request: Request,
    text: str = Form(...),
    doc_type: str = Form("INVOICE"),
    customer_email: Optional[str] = Form(None),
    payment_terms: Optional[str] = Form(None),
    deposit_paid: float = Form(0.0),
    receipt: Optional[UploadFile] = File(None),
    x_app_pin: Optional[str] = Header(None),
):
    require_auth(request, x_app_pin)
    image_bytes = None
    image_mime = "image/jpeg"
    if receipt and receipt.filename:
        image_bytes = await receipt.read(MAX_RECEIPT_BYTES + 1)
        if len(image_bytes) > MAX_RECEIPT_BYTES:
            raise HTTPException(status_code=413, detail="Receipt image exceeds 8 MB limit.")
        image_mime = receipt.content_type or "image/jpeg"
        if not image_mime.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
    as_est = (doc_type or "INVOICE").strip().upper() == "ESTIMATE"
    return create_draft_from_text_or_image(
        text.strip(),
        image_bytes=image_bytes,
        image_mime=image_mime,
        as_estimate=as_est,
        customer_email=customer_email,
        payment_terms=payment_terms,
        deposit_paid=deposit_paid,
    )


@app.post("/api/edit")
def api_edit(body: EditRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    return edit_invoice(body.text.strip(), invoice_num=body.invoice_num)


@app.post("/api/approve")
def api_approve(body: ApproveRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    return approve_invoice(
        invoice_num=body.invoice_num,
        customer_email=body.customer_email,
        payment_terms=body.payment_terms,
    )


@app.post("/api/convert/{invoice_num:path}")
def api_convert_estimate(invoice_num: str, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """
            SELECT invoice_num, client_name, job_site, total, pdf_path, payload_json,
                   customer_email, deposit_paid, payment_terms, status
            FROM invoices WHERE invoice_num = ?
            """,
            (str(invoice_num),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Estimate not found.")
        old_num, c_name, job_site, total, old_pdf, payload_json, cust_email, dep_paid, terms_label, old_status = row

        if not (old_status in ("ESTIMATE", "SENT") or str(old_num).startswith("EST-")):
            raise HTTPException(status_code=400, detail="Only estimates can be converted to invoices.")
        if old_status == "CONVERTED":
            raise HTTPException(status_code=400, detail="This estimate has already been converted.")

        new_num, new_year, new_seq = get_next_invoice_id(conn, is_estimate=False)
        today_str = datetime.now().strftime("%m/%d/%Y")
        terms = terms_label or DEFAULT_PAYMENT_TERMS
        due_date = calc_due_date(today_str, terms)
        dep = float(dep_paid or 0.0)

        data_dict = json.loads(payload_json) if payload_json else {"client_name": c_name, "job_site": job_site, "labor_hours": 0.0, "materials_or_expenses": []}
        rate = float(data_dict.get("hourly_rate") if data_dict.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
        data_dict["hourly_rate"] = rate
        labor_total = round(float(data_dict.get("labor_hours", 0.0)) * rate, 2)
        new_pdf = render_and_save_pdf(
            new_num, today_str, data_dict, rate, labor_total, float(total),
            status="DRAFT", due_date=due_date, deposit_paid=dep, payment_terms=terms,
        )

        conn.execute(
            """
            INSERT INTO invoices (
                invoice_num, inv_year, inv_seq, client_name, job_site, total,
                status, pdf_path, payload_json, created_at, customer_email,
                due_date, deposit_paid, payment_terms, reminder_count
            ) VALUES (?, ?, ?, ?, ?, ?, 'DRAFT', ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (new_num, new_year, new_seq, c_name, job_site, float(total), new_pdf, json.dumps(data_dict), today_str, cust_email, due_date, dep, terms),
        )
        conn.execute("UPDATE invoices SET status='CONVERTED' WHERE invoice_num = ?", (old_num,))
        conn.commit()

    summary = format_summary(new_num, data_dict, rate, labor_total, float(total), prefix="Draft Invoice", deposit_paid=dep, due_date=due_date, payment_terms=terms)
    return {
        "reply": f"Converted {old_num} to Invoice #{new_num} (DRAFT).",
        "summary": summary,
        "invoice_num": new_num,
        "total": float(total),
        "deposit_paid": dep,
        "balance_due": max(round(float(total) - dep, 2), 0.0),
        "customer_email": cust_email or "",
        "due_date": due_date,
        "payment_terms": terms,
        "pdf_filename": os.path.basename(new_pdf),
        "status": "DRAFT",
    }


@app.post("/api/deposit")
def api_update_deposit(body: DepositRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT invoice_num, client_name, total, payload_json, created_at, status,
                   customer_email, due_date, payment_terms, paid_date, payment_method
            FROM invoices WHERE invoice_num = ?
            """,
            (str(body.invoice_num),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        inv_num, c_name, total, payload_json, created_at, status, cust_email, due_date, old_terms, paid_date, pay_method = row

        if status in ("PAID", "VOID", "CONVERTED"):
            raise HTTPException(status_code=400, detail=f"Cannot modify deposit/terms on a {status} document.")
        total_f = float(total or 0.0)
        dep = round(float(body.deposit_paid or 0.0), 2)
        if dep > total_f:
            raise HTTPException(status_code=400, detail=f"Deposit (${dep:.2f}) cannot exceed total (${total_f:.2f}).")

        terms = (body.payment_terms or old_terms or DEFAULT_PAYMENT_TERMS).strip()
        allowed_terms = {"Due on receipt", "Net 15", "Net 30", "Net 45", "Net 60", DEFAULT_PAYMENT_TERMS}
        if terms not in allowed_terms:
            raise HTTPException(status_code=400, detail="Invalid payment terms.")
        due = calc_due_date(created_at, terms) if body.payment_terms else (due_date or calc_due_date(created_at, terms))
        data_dict = json.loads(payload_json) if payload_json else {"client_name": c_name, "job_site": "", "labor_hours": 0.0, "materials_or_expenses": []}
        try:
            rate = float(data_dict.get("hourly_rate") if data_dict.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
        except (KeyError, TypeError, ValueError):
            rate = DEFAULT_RATE
        labor_total = round(float(data_dict.get("labor_hours", 0.0)) * rate, 2)
        pdf_path = render_and_save_pdf(
            inv_num, created_at, data_dict, rate, labor_total, total_f,
            status=status, due_date=due, deposit_paid=dep,
            payment_terms=terms, paid_date=paid_date or "", payment_method=pay_method or "",
        )
        with conn:
            conn.execute(
                "UPDATE invoices SET deposit_paid=?, payment_terms=?, due_date=?, pdf_path=? WHERE invoice_num=?",
                (dep, terms, due, pdf_path, inv_num),
            )

    balance = max(round(total_f - dep, 2), 0.0)
    summary = format_summary(inv_num, data_dict, rate, labor_total, total_f, prefix=status.title(), deposit_paid=dep, due_date=due, payment_terms=terms)
    return {
        "reply": f"Updated #{inv_num}: Deposit ${dep:.2f}, Balance Due ${balance:.2f}, Terms: {terms}.",
        "summary": summary,
        "invoice_num": inv_num,
        "total": total_f,
        "deposit_paid": dep,
        "balance_due": balance,
        "customer_email": cust_email or "",
        "due_date": due,
        "payment_terms": terms,
        "pdf_filename": os.path.basename(pdf_path),
        "status": status,
    }


@app.post("/api/mark-paid")
def api_mark_paid(body: MarkPaidRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    paid_date = (body.paid_date or datetime.now().strftime("%m/%d/%Y")).strip()
    pay_method = (body.payment_method or "Check").strip()

    with get_db() as conn:
        row = conn.execute(
            """
            SELECT invoice_num, client_name, total, payload_json, created_at,
                   due_date, deposit_paid, payment_terms, customer_email, status
            FROM invoices WHERE invoice_num = ?
            """,
            (str(body.invoice_num),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        inv_num, c_name, total, payload_json, created_at, due_date, dep_paid, terms_label, cust_email, status = row

        if status != "APPROVED":
            raise HTTPException(status_code=400, detail="Only APPROVED invoices can be marked as PAID.")

        data_dict = json.loads(payload_json) if payload_json else {"client_name": c_name, "job_site": "", "labor_hours": 0.0, "materials_or_expenses": []}
        rate = float(data_dict.get("hourly_rate") if data_dict.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
        labor_total = round(float(data_dict.get("labor_hours", 0.0)) * rate, 2)
        terms = terms_label or DEFAULT_PAYMENT_TERMS
        pdf_path = render_and_save_pdf(
            inv_num, created_at, data_dict, rate, labor_total, float(total),
            status="PAID", due_date=due_date or "", deposit_paid=float(total),
            payment_terms=terms, paid_date=paid_date, payment_method=pay_method,
        )
        with conn:
            cursor = conn.execute(
                "UPDATE invoices SET status='PAID', paid_date=?, payment_method=?, deposit_paid=?, pdf_path=? WHERE invoice_num=? AND status='APPROVED'",
                (paid_date, pay_method, float(total), pdf_path, inv_num),
            )
            if cursor.rowcount == 0:
                raise HTTPException(status_code=409, detail="Invoice status changed concurrently.")

    summary = format_summary(inv_num, data_dict, rate, labor_total, float(total), prefix="Paid", deposit_paid=float(total), due_date=due_date or "", payment_terms=terms)
    return {
        "reply": f"Invoice #{inv_num} marked PAID ({pay_method} on {paid_date}).",
        "summary": summary,
        "invoice_num": inv_num,
        "total": float(total),
        "deposit_paid": float(total),
        "balance_due": 0.0,
        "paid_date": paid_date,
        "payment_method": pay_method,
        "customer_email": cust_email or "",
        "due_date": due_date or "",
        "payment_terms": terms,
        "pdf_filename": os.path.basename(pdf_path),
        "status": "PAID",
    }


@app.post("/api/reminder")
def api_send_reminder(body: ReminderRequest, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT invoice_num, client_name, total, deposit_paid, pdf_path,
                   customer_email, due_date, reminder_count, status
            FROM invoices WHERE invoice_num = ?
            """,
            (str(body.invoice_num),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Invoice not found.")
        inv_num, c_name, total, dep_paid, pdf_path, old_email, due_date, rem_count, status = row

    if status != "APPROVED":
        raise HTTPException(status_code=400, detail="Payment reminders can only be sent for APPROVED unpaid invoices.")

    target_email = (body.customer_email or old_email or "").strip()
    if not is_valid_email(target_email):
        raise HTTPException(status_code=400, detail="Please enter a valid customer email address.")
    balance_due = max(round(float(total) - float(dep_paid or 0.0), 2), 0.0)
    try:
        email_status = send_invoice_email(
            target_email, inv_num, c_name, balance_due, pdf_path,
            is_estimate=False, is_reminder=True, due_date=due_date or "",
        )
    except Exception:
        logger.exception("Failed to send reminder for invoice %s", inv_num)
        raise HTTPException(status_code=502, detail="Failed to send reminder email.")

    now_str = datetime.now().strftime("%m/%d/%Y %H:%M")
    new_count = int(rem_count or 0) + 1
    with get_db() as conn:
        with conn:
            conn.execute(
                "UPDATE invoices SET customer_email=?, last_reminded_at=?, reminder_count=? WHERE invoice_num=?",
                (target_email, now_str, new_count, inv_num),
            )

    return {
        "reply": f"{email_status} (Reminder #{new_count})",
        "invoice_num": inv_num,
        "reminder_count": new_count,
        "last_reminded_at": now_str,
    }


@app.post("/api/reminders/run")
def api_run_auto_reminders(x_cron_secret: Optional[str] = Header(None)):
    """Trigger endpoint (e.g. for Hermes daily cron) secured by CRON_SECRET (S3)."""
    if not CRON_SECRET or not hmac.compare_digest((x_cron_secret or "").strip(), CRON_SECRET):
        raise HTTPException(status_code=401, detail="Invalid or missing cron secret.")

    milestones = [(7, 0), (15, 1), (30, 2)]
    sent = []
    errors = []

    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT invoice_num, client_name, total, deposit_paid, pdf_path,
                   customer_email, due_date, last_reminded_at, reminder_count
            FROM invoices WHERE status = 'APPROVED' AND due_date IS NOT NULL
            """
        ).fetchall()

    today_prefix = datetime.now().strftime("%m/%d/%Y")
    for inv_num, c_name, total, dep_paid, pdf_path, cust_email, due_date, last_rem, rem_count in rows:
        overdue_d = days_overdue(due_date)
        rc = int(rem_count or 0)
        if not any(overdue_d >= min_d and rc == req_rc for min_d, req_rc in milestones):
            continue
        if last_rem and last_rem.startswith(today_prefix):
            continue
        if not is_valid_email(cust_email or ""):
            continue
        balance_due = max(round(float(total) - float(dep_paid or 0.0), 2), 0.0)
        if balance_due <= 0:
            continue
        try:
            status_msg = send_invoice_email(
                cust_email, inv_num, c_name, balance_due, pdf_path,
                is_estimate=False, is_reminder=True, due_date=due_date,
            )
            now_str = datetime.now().strftime("%m/%d/%Y %H:%M")
            with get_db() as conn:
                with conn:
                    conn.execute(
                        "UPDATE invoices SET last_reminded_at=?, reminder_count=? WHERE invoice_num=?",
                        (now_str, rc + 1, inv_num),
                    )
            sent.append({"invoice_num": inv_num, "client_name": c_name, "days_overdue": overdue_d, "status": status_msg})
        except Exception as e:
            errors.append({"invoice_num": inv_num, "error": str(e)})

    return {"checked": len(rows), "reminders_sent": len(sent), "details": sent, "errors": errors}


@app.get("/api/export/csv")
def api_export_csv(request: Request, year: Optional[int] = Query(None), x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    target_year = year or datetime.now().year
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT invoice_num, created_at, due_date, client_name, job_site, status,
                   total, deposit_paid, paid_date, payment_method, payment_terms,
                   customer_email, payload_json
            FROM invoices WHERE inv_year = ?
            ORDER BY inv_seq ASC
            """,
            (target_year,),
        ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Invoice #", "Date", "Due Date", "Client", "Job Site", "Status",
        "Labor Hours", "Hourly Rate", "Materials/Expenses", "Total",
        "Deposit/Paid", "Balance Due", "Paid Date", "Payment Method",
        "Payment Terms", "Customer Email",
    ])
    for r in rows:
        inv_num, created_at, due_date, c_name, job_site, status, total, dep_paid, paid_date, pay_method, terms, cust_email, payload_json = r
        try:
            p = json.loads(payload_json) if payload_json else {}
        except Exception:
            p = {}
        hours = float(p.get("labor_hours", 0.0))
        rate = float(p.get("hourly_rate") if p.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
        exp_sum = round(sum(float(i.get("amount", 0.0)) for i in p.get("materials_or_expenses", [])), 2)
        total_f = float(total or 0.0)
        dep_f = float(dep_paid or 0.0)
        bal = max(round(total_f - dep_f, 2), 0.0)
        writer.writerow([
            csv_safe(inv_num), csv_safe(created_at), csv_safe(due_date or ""),
            csv_safe(c_name), csv_safe(job_site), csv_safe(status),
            hours, f"{rate:.2f}", f"{exp_sum:.2f}", f"{total_f:.2f}",
            f"{dep_f:.2f}", f"{bal:.2f}", csv_safe(paid_date or ""),
            csv_safe(pay_method or ""), csv_safe(terms or ""), csv_safe(cust_email or ""),
        ])

    output.seek(0)
    filename = f"MABerne_Invoices_{target_year}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.delete("/api/invoice/{invoice_num:path}")
def api_delete_invoice(invoice_num: str, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        row = conn.execute(
            "SELECT status FROM invoices WHERE invoice_num = ?",
            (str(invoice_num),),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Invoice #{invoice_num} not found.")
        status = row[0]
        if status == "PAID":
            raise HTTPException(status_code=400, detail="PAID invoices cannot be deleted or voided.")
        with conn:
            conn.execute("UPDATE invoices SET status='VOID' WHERE invoice_num = ?", (str(invoice_num),))
    return {"voided": str(invoice_num), "message": f"Voided #{invoice_num} (preserved for numbering history)."}


@app.get("/api/invoices")
def api_list_invoices(request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT invoice_num, client_name, job_site, total, status, pdf_path, created_at,
                   payload_json, customer_email, due_date, paid_date, payment_method,
                   deposit_paid, payment_terms, last_reminded_at, reminder_count
            FROM invoices ORDER BY rowid DESC LIMIT 50
            """
        ).fetchall()
    result = []
    for r in rows:
        (inv_num, c_name, job_site, total, status, pdf_path, created_at, payload_json,
         cust_email, due_date, paid_date, pay_method, dep_paid, terms_label, last_rem, rem_count) = r
        try:
            data_dict = json.loads(payload_json) if payload_json else {"client_name": c_name, "job_site": job_site, "labor_hours": 0.0, "materials_or_expenses": []}
        except Exception:
            data_dict = {"client_name": c_name, "job_site": job_site, "labor_hours": 0.0, "materials_or_expenses": []}
        rate = float(data_dict.get("hourly_rate") if data_dict.get("hourly_rate") is not None else get_client_info(c_name)["hourly_rate"])
        labor_total = round(float(data_dict.get("labor_hours", 0.0)) * rate, 2)
        dep = float(dep_paid or 0.0)
        balance_due = max(round(float(total or 0.0) - dep, 2), 0.0)
        overdue = is_invoice_overdue(status, due_date)
        prefix = status.title()
        summary = format_summary(
            inv_num, data_dict, rate, labor_total, float(total or 0.0),
            prefix=prefix, deposit_paid=dep, due_date=due_date or "", payment_terms=terms_label or DEFAULT_PAYMENT_TERMS,
        )
        result.append({
            "invoice_num": inv_num,
            "client_name": c_name,
            "job_site": job_site,
            "total": float(total or 0.0),
            "deposit_paid": dep,
            "balance_due": balance_due,
            "status": status,
            "is_overdue": overdue,
            "customer_email": cust_email or "",
            "due_date": due_date or "",
            "paid_date": paid_date or "",
            "payment_method": pay_method or "",
            "payment_terms": terms_label or DEFAULT_PAYMENT_TERMS,
            "last_reminded_at": last_rem or "",
            "reminder_count": int(rem_count or 0),
            "pdf_filename": os.path.basename(pdf_path) if pdf_path else "",
            "created_at": created_at,
            "summary": summary,
        })
    return result


@app.get("/pdf/{filename}")
def get_pdf(filename: str, request: Request, x_app_pin: Optional[str] = Header(None)):
    require_auth(request, x_app_pin)
    safe_name = os.path.basename(filename)
    pdf_dir = Path(PDF_DIR).resolve()
    full_path = (pdf_dir / safe_name).resolve()
    if not full_path.is_relative_to(pdf_dir) or not full_path.is_file():
        raise HTTPException(status_code=404, detail="PDF not found")
    return FileResponse(str(full_path), media_type="application/pdf", filename=safe_name)


@app.post("/webhook/message")
def handle_message(msg: IncomingMessage, x_webhook_secret: Optional[str] = Header(None)):
    if not WEBHOOK_SECRET or not hmac.compare_digest((x_webhook_secret or "").strip(), WEBHOOK_SECRET):
        raise HTTPException(status_code=401, detail="Invalid or missing webhook secret.")

    text_clean = msg.text.strip()
    text_upper = text_clean.upper()

    if text_upper in {"YES", "APPROVE", "SEND", "OK"}:
        return approve_invoice()
    if re.match(r"^YES\s+\S+@\S+", text_clean, re.IGNORECASE):
        email_part = text_clean.split(" ", 1)[1].strip()
        return approve_invoice(customer_email=email_part)
    if re.match(r"^EDIT\b", text_clean, re.IGNORECASE):
        return edit_invoice(text_clean)

    as_est = bool(re.match(r"^(ESTIMATE|QUOTE)\b", text_clean, re.IGNORECASE))
    return create_draft_from_text_or_image(text_clean, as_estimate=as_est)


# ---------------- MOBILE-FIRST WEB UI (XSS-SAFE + COOKIE AUTH) ----------------

MOBILE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="MABerne Invoice">
<title>__COMPANY_NAME__</title>
<style>
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #f2f4f7; color: #1a1f2c; margin: 0; padding: 14px;
  }
  .wrap { max-width: 540px; margin: 0 auto; }
  .card {
    background: #fff; border-radius: 14px; padding: 16px;
    margin-bottom: 14px; box-shadow: 0 2px 10px rgba(0,0,0,0.06);
  }
  h1 { font-size: 19px; margin: 0 0 4px 0; }
  .sub { font-size: 13px; color: #667085; margin: 0 0 12px 0; }
  label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 5px; color: #344054; }
  textarea, input[type="text"], input[type="email"], input[type="password"], input[type="number"], select {
    width: 100%; border: 1px solid #d0d5dd; border-radius: 10px;
    padding: 11px; font-size: 15px; font-family: inherit; margin-bottom: 10px; background: #fff;
  }
  textarea { min-height: 90px; resize: vertical; }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .stats { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .stat-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; text-align: center; }
  .stat-lbl { font-size: 11px; color: #667085; font-weight: 600; }
  .stat-val { font-size: 16px; font-weight: 800; margin-top: 3px; }
  .stat-green { color: #15803d; }
  .file-btn {
    display: block; width: 100%; text-align: center; padding: 11px;
    border: 2px dashed #98a2b3; border-radius: 10px; color: #344054;
    font-weight: 600; margin-bottom: 10px; background: #f9fafb; cursor: pointer; font-size: 14px;
  }
  input[type="file"] { display: none; }
  button {
    width: 100%; border: none; border-radius: 10px; padding: 13px;
    font-size: 15px; font-weight: 700; cursor: pointer; margin-bottom: 8px;
  }
  .btn-primary { background: #1d4ed8; color: #fff; }
  .btn-green { background: #15803d; color: #fff; }
  .btn-amber { background: #b45309; color: #fff; }
  .btn-teal { background: #0f766e; color: #fff; }
  .btn-gray { background: #e4e7ec; color: #1d2939; }
  .btn-red { background: #fee2e2; color: #b91c1c; margin-top: 4px; }
  button:disabled { opacity: 0.6; }
  pre {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 12px; white-space: pre-wrap; font-size: 13.5px; line-height: 1.5; margin: 0 0 12px 0;
  }
  .pdf-link {
    display: block; text-align: center; padding: 11px; border-radius: 10px;
    background: #eff6ff; color: #1d4ed8; text-decoration: none; font-weight: 700; margin-bottom: 10px;
  }
  .status { font-size: 14px; color: #15803d; font-weight: 600; margin-top: 6px; }
  .err { font-size: 14px; color: #b91c1c; font-weight: 600; margin-top: 6px; }
  .hidden { display: none; }
  .inv-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 8px; border-bottom: 1px solid #eaecf0; font-size: 13.5px;
    border-radius: 8px; cursor: pointer;
  }
  .inv-row:hover { background: #f8fafc; }
  .inv-row:last-child { border-bottom: none; }
  .badge { font-size: 10.5px; font-weight: 700; padding: 3px 7px; border-radius: 99px; display: inline-block; }
  .DRAFT { background: #fef3c7; color: #92400e; }
  .ESTIMATE, .SENT { background: #e0e7ff; color: #3730a3; }
  .CONVERTED, .VOID { background: #f1f5f9; color: #475569; }
  .APPROVED { background: #dbeafe; color: #1e40af; }
  .OVERDUE { background: #fee2e2; color: #b91c1c; }
  .PAID { background: #dcfce7; color: #166534; }
  .tap-hint { font-size: 12px; color: #667085; margin: -4px 0 10px 0; }
  .divider { border-top: 1px solid #eaecf0; margin: 12px 0; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; }
  .logout-btn { width: auto; padding: 6px 12px; font-size: 12px; margin: 0; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="top-bar">
      <h1>__COMPANY_NAME__</h1>
      <button id="btn-logout" class="btn-gray logout-btn hidden" onclick="logout()">Log out</button>
    </div>
    <p class="sub">Voice-to-Invoice, Estimates &amp; Payment Tracker</p>

    <div id="pin-box">
      <label for="pin">Enter PIN / Passphrase</label>
      <input id="pin" type="password" placeholder="Enter APP_PIN">
      <button class="btn-primary" onclick="unlock()">Unlock</button>
      <div id="pin-err" class="err"></div>
    </div>

    <div id="app-box" class="hidden">
      <div class="stats">
        <div class="stat-box">
          <div class="stat-lbl">Paid (YTD)</div>
          <div class="stat-val stat-green" id="stat-paid">$0</div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">Outstanding</div>
          <div class="stat-val" id="stat-out">$0</div>
        </div>
        <div class="stat-box">
          <div class="stat-lbl">Expenses (YTD)</div>
          <div class="stat-val" id="stat-exp">$0</div>
        </div>
      </div>
      <div id="stat-overdue-note" class="err hidden" style="margin:0 0 8px 0;font-size:12.5px;"></div>
      <a id="csv-link" class="pdf-link" href="/api/export/csv" style="background:#f1f5f9;color:#334155;font-size:13px;padding:9px;">Download YTD CSV (Tax Ready)</a>

      <div class="divider"></div>

      <label for="client-pick">Repeat Customer (Auto-Fill)</label>
      <select id="client-pick" onchange="applyClientPick()">
        <option value="">-- New / Select Repeat Customer --</option>
      </select>

      <div class="row-2">
        <div>
          <label for="doc-type">Document Type</label>
          <select id="doc-type">
            <option value="INVOICE">Invoice</option>
            <option value="ESTIMATE">Estimate / Quote</option>
          </select>
        </div>
        <div>
          <label for="pay-terms">Payment Terms</label>
          <select id="pay-terms">
            <option value="Due on receipt">Due on receipt</option>
            <option value="Net 15" selected>Net 15</option>
            <option value="Net 30">Net 30</option>
          </select>
        </div>
      </div>

      <div class="row-2">
        <div>
          <label for="draft-email">Customer Email</label>
          <input id="draft-email" type="email" placeholder="customer@example.com">
        </div>
        <div>
          <label for="draft-deposit">Deposit Paid ($)</label>
          <input id="draft-deposit" type="number" step="0.01" min="0" value="0">
        </div>
      </div>

      <label for="job-text">Job Details (Tap keyboard mic to talk)</label>
      <textarea id="job-text" placeholder="Example: Brandon Berne, 63 Harrison Ave, Bellevue KY 41073, 20.5 hours labor at $55 an hour"></textarea>

      <label class="file-btn" for="receipt-file" id="file-label">Snap / Upload Receipt Photo (Optional)</label>
      <input id="receipt-file" type="file" accept="image/*" capture="environment" onchange="filePicked()">

      <button class="btn-primary" id="btn-draft" onclick="createDraft()">Create Draft</button>
      <div id="msg-err" class="err"></div>
    </div>
  </div>

  <div class="card hidden" id="preview-card">
    <h1 id="preview-title">Selected Document</h1>
    <pre id="preview-text"></pre>
    <a id="pdf-link" class="pdf-link" target="_blank" href="#">View PDF</a>

    <button class="btn-teal hidden" id="btn-convert" onclick="convertEstimate()">Convert Estimate to Invoice</button>

    <label for="cust-email">Customer Email</label>
    <input id="cust-email" type="email" placeholder="customer@example.com">
    <button class="btn-green" id="btn-approve" onclick="approveDraft()">Approve &amp; Email</button>

    <div class="divider"></div>
    <div class="row-2">
      <div>
        <label for="dep-input">Deposit / Amount Paid ($)</label>
        <input id="dep-input" type="number" step="0.01" min="0" value="0">
      </div>
      <div>
        <label for="terms-input">Payment Terms</label>
        <select id="terms-input">
          <option value="Due on receipt">Due on receipt</option>
          <option value="Net 15">Net 15</option>
          <option value="Net 30">Net 30</option>
        </select>
      </div>
    </div>
    <button class="btn-gray" id="btn-deposit" onclick="updateDeposit()">Save Deposit / Terms</button>

    <div class="divider"></div>
    <div class="row-2">
      <div>
        <label for="pay-method">Payment Method</label>
        <select id="pay-method">
          <option value="Check">Check</option>
          <option value="Cash">Cash</option>
          <option value="Zelle">Zelle</option>
          <option value="Venmo">Venmo</option>
          <option value="Card">Card</option>
        </select>
      </div>
      <div style="display:flex;align-items:flex-end;">
        <button class="btn-green" id="btn-paid" onclick="markPaid()" style="margin-bottom:10px;">Mark as Paid</button>
      </div>
    </div>

    <button class="btn-amber" id="btn-remind" onclick="sendReminder()">Send Payment Reminder Email</button>

    <div class="divider"></div>
    <label for="edit-text">Need a change to this draft?</label>
    <input id="edit-text" type="text" placeholder="e.g. change labor to 10 hours">
    <button class="btn-gray" id="btn-edit" onclick="editDraft()">Update Selected</button>

    <button class="btn-red" id="btn-delete" onclick="voidInvoice()">Void Selected</button>

    <div id="action-status" class="status"></div>
    <div id="action-err" class="err"></div>
  </div>

  <div class="card hidden" id="history-card">
    <h1>Recent Invoices &amp; Estimates</h1>
    <p class="tap-hint">Tap any item below to view, edit, mark paid, convert, or remind.</p>
    <div id="history-list"></div>
  </div>
</div>

<script>
let currentInvNum = null;
let cachedInvoices = [];
let cachedClients = [];

function fmtMoney(n) {
  return "$" + Number(n || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function filePicked() {
  const f = document.getElementById("receipt-file").files[0];
  document.getElementById("file-label").innerText = f ? "Attached: " + f.name : "Snap / Upload Receipt Photo (Optional)";
}

async function checkSession() {
  const res = await fetch("/api/invoices", { credentials: "same-origin" });
  if (res.ok) {
    document.getElementById("pin-box").classList.add("hidden");
    document.getElementById("app-box").classList.remove("hidden");
    document.getElementById("history-card").classList.remove("hidden");
    document.getElementById("btn-logout").classList.remove("hidden");
    renderHistory(await res.json());
    refreshDashboard();
    refreshClients();
  }
}

async function unlock() {
  const val = document.getElementById("pin").value.trim();
  const errEl = document.getElementById("pin-err");
  errEl.innerText = "";
  const fd = new FormData();
  fd.append("pin", val);
  const res = await fetch("/api/login", { method: "POST", body: fd, credentials: "same-origin" });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    errEl.innerText = data.detail || "Wrong PIN. Try again.";
    return;
  }
  document.getElementById("pin").value = "";
  await checkSession();
}

async function logout() {
  await fetch("/api/logout", { method: "POST", credentials: "same-origin" });
  location.reload();
}

async function refreshDashboard() {
  const res = await fetch("/api/summary", { credentials: "same-origin" });
  if (!res.ok) return;
  const s = await res.json();
  document.getElementById("stat-paid").innerText = fmtMoney(s.paid_ytd);
  document.getElementById("stat-out").innerText = fmtMoney(s.outstanding);
  document.getElementById("stat-exp").innerText = fmtMoney(s.expenses_ytd);
  const note = document.getElementById("stat-overdue-note");
  if (s.overdue_count > 0) {
    note.innerText = s.overdue_count + " overdue invoice(s) totaling " + fmtMoney(s.overdue);
    note.classList.remove("hidden");
  } else {
    note.classList.add("hidden");
  }
}

async function refreshClients() {
  const res = await fetch("/api/clients", { credentials: "same-origin" });
  if (!res.ok) return;
  cachedClients = await res.json();
  const sel = document.getElementById("client-pick");
  sel.innerHTML = "";
  const defOpt = document.createElement("option");
  defOpt.value = "";
  defOpt.textContent = "-- New / Select Repeat Customer --";
  sel.appendChild(defOpt);
  for (const c of cachedClients) {
    const opt = document.createElement("option");
    opt.value = c.name;
    opt.textContent = `${c.name} ($${Number(c.hourly_rate).toFixed(2)}/hr)`;
    sel.appendChild(opt);
  }
}

function applyClientPick() {
  const name = document.getElementById("client-pick").value;
  if (!name) return;
  const c = cachedClients.find(x => x.name === name);
  if (!c) return;
  if (c.email) document.getElementById("draft-email").value = c.email;
  const ta = document.getElementById("job-text");
  if (!ta.value.trim()) {
    const addr = c.default_address ? `, ${c.default_address}` : "";
    ta.value = `${c.name}${addr}, `;
  }
}

function selectInvoice(invNum) {
  const inv = cachedInvoices.find(x => String(x.invoice_num) === String(invNum));
  if (!inv) return;
  showPreview(inv);
}

function renderHistory(items) {
  cachedInvoices = items || [];
  const box = document.getElementById("history-list");
  box.innerHTML = "";
  if (!cachedInvoices.length) {
    const empty = document.createElement("div");
    empty.className = "sub";
    empty.textContent = "No invoices yet.";
    box.appendChild(empty);
    return;
  }
  for (const i of cachedInvoices) {
    const row = document.createElement("div");
    row.className = "inv-row";
    row.addEventListener("click", () => selectInvoice(i.invoice_num));

    const left = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = `#${i.invoice_num} `;
    left.appendChild(strong);
    left.appendChild(document.createTextNode(i.client_name));
    left.appendChild(document.createElement("br"));

    const sub = document.createElement("span");
    sub.style.color = "#667085";
    sub.style.fontSize = "12px";
    const remNote = i.reminder_count > 0 ? ` · Reminded ${i.reminder_count}x` : "";
    const dueNote = i.due_date && i.status === "APPROVED" ? ` · Due ${i.due_date}` : "";
    sub.textContent = `${i.job_site}${dueNote}${remNote}`;
    left.appendChild(sub);
    left.appendChild(document.createElement("br"));

    const link = document.createElement("a");
    link.href = `/pdf/${encodeURIComponent(i.pdf_filename)}`;
    link.target = "_blank";
    link.style.color = "#1d4ed8";
    link.style.fontSize = "12px";
    link.textContent = "Open PDF";
    link.addEventListener("click", (e) => e.stopPropagation());
    left.appendChild(link);

    const right = document.createElement("div");
    right.style.textAlign = "right";
    const amt = document.createElement("strong");
    amt.textContent = fmtMoney(i.balance_due !== undefined ? i.balance_due : i.total);
    right.appendChild(amt);
    right.appendChild(document.createElement("br"));

    const badge = document.createElement("span");
    const badgeClass = i.is_overdue ? "OVERDUE" : i.status;
    badge.className = `badge ${badgeClass}`;
    badge.textContent = i.is_overdue ? "OVERDUE" : i.status;
    right.appendChild(badge);

    row.appendChild(left);
    row.appendChild(right);
    box.appendChild(row);
  }
}

async function refreshAll() {
  const res = await fetch("/api/invoices", { credentials: "same-origin" });
  if (res.ok) renderHistory(await res.json());
  refreshDashboard();
  refreshClients();
}

async function createDraft() {
  const text = document.getElementById("job-text").value.trim();
  const file = document.getElementById("receipt-file").files[0];
  const err = document.getElementById("msg-err");
  err.innerText = "";
  if (!text && !file) { err.innerText = "Enter job details or attach a receipt first."; return; }

  const btn = document.getElementById("btn-draft");
  btn.disabled = true; btn.innerText = "Creating...";
  const fd = new FormData();
  fd.append("text", text || "Create invoice from attached receipt");
  fd.append("doc_type", document.getElementById("doc-type").value);
  fd.append("payment_terms", document.getElementById("pay-terms").value);
  fd.append("customer_email", document.getElementById("draft-email").value.trim());
  fd.append("deposit_paid", document.getElementById("draft-deposit").value || "0");
  if (file) fd.append("receipt", file);

  try {
    const res = await fetch("/api/draft", { method: "POST", body: fd, credentials: "same-origin" });
    const rawText = await res.text();
    let data = {};
    try { data = JSON.parse(rawText); } catch { throw new Error(rawText || "Server error"); }
    if (!res.ok) throw new Error(data.detail || "Failed to create draft");
    showPreview(data);
    document.getElementById("draft-deposit").value = "0";
    refreshAll();
  } catch (e) {
    err.innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Create Draft";
  }
}

function showPreview(data) {
  currentInvNum = String(data.invoice_num);
  document.getElementById("preview-card").classList.remove("hidden");
  const st = data.is_overdue ? "OVERDUE" : (data.status || "DRAFT");
  document.getElementById("preview-title").innerText = "#" + currentInvNum + " (" + st + ")";
  document.getElementById("preview-text").innerText = data.summary || data.reply;
  document.getElementById("pdf-link").href = "/pdf/" + encodeURIComponent(data.pdf_filename);
  document.getElementById("cust-email").value = data.customer_email || "";
  document.getElementById("dep-input").value = data.deposit_paid || 0;
  if (data.payment_terms) document.getElementById("terms-input").value = data.payment_terms;

  const isEst = (data.status === "ESTIMATE" || data.status === "SENT") || currentInvNum.startsWith("EST-");
  document.getElementById("btn-convert").classList.toggle("hidden", !isEst || data.status === "CONVERTED" || data.status === "VOID");
  document.getElementById("btn-paid").classList.toggle("hidden", isEst || data.status !== "APPROVED");
  document.getElementById("btn-remind").classList.toggle("hidden", isEst || data.status !== "APPROVED");

  document.getElementById("action-status").innerText = "";
  document.getElementById("action-err").innerText = "";
  document.getElementById("preview-card").scrollIntoView({ behavior: "smooth" });
}

async function editDraft() {
  const text = document.getElementById("edit-text").value.trim();
  if (!text || !currentInvNum) return;
  const btn = document.getElementById("btn-edit");
  btn.disabled = true; btn.innerText = "Updating...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ invoice_num: currentInvNum, text: "EDIT " + text })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Edit failed");
    showPreview(data);
    document.getElementById("edit-text").value = "";
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Update Selected";
  }
}

async function approveDraft() {
  const email = document.getElementById("cust-email").value.trim();
  const terms = document.getElementById("terms-input").value;
  const btn = document.getElementById("btn-approve");
  btn.disabled = true; btn.innerText = "Approving...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ invoice_num: currentInvNum, customer_email: email, payment_terms: terms })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Approve failed");
    document.getElementById("action-status").innerText = data.reply;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Approve & Email";
  }
}

async function convertEstimate() {
  if (!currentInvNum) return;
  const btn = document.getElementById("btn-convert");
  btn.disabled = true; btn.innerText = "Converting...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/convert/" + encodeURIComponent(currentInvNum), {
      method: "POST", credentials: "same-origin"
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Conversion failed");
    showPreview(data);
    document.getElementById("action-status").innerText = data.reply;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Convert Estimate to Invoice";
  }
}

async function updateDeposit() {
  if (!currentInvNum) return;
  const btn = document.getElementById("btn-deposit");
  btn.disabled = true; btn.innerText = "Saving...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/deposit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({
        invoice_num: currentInvNum,
        deposit_paid: parseFloat(document.getElementById("dep-input").value || "0"),
        payment_terms: document.getElementById("terms-input").value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Update failed");
    showPreview(data);
    document.getElementById("action-status").innerText = data.reply;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Save Deposit / Terms";
  }
}

async function markPaid() {
  if (!currentInvNum) return;
  const btn = document.getElementById("btn-paid");
  btn.disabled = true; btn.innerText = "Saving...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/mark-paid", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({
        invoice_num: currentInvNum,
        payment_method: document.getElementById("pay-method").value
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to mark paid");
    showPreview(data);
    document.getElementById("action-status").innerText = data.reply;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Mark as Paid";
  }
}

async function sendReminder() {
  if (!currentInvNum) return;
  const btn = document.getElementById("btn-remind");
  btn.disabled = true; btn.innerText = "Sending...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/reminder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({
        invoice_num: currentInvNum,
        customer_email: document.getElementById("cust-email").value.trim()
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Reminder failed");
    document.getElementById("action-status").innerText = data.reply;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Send Payment Reminder Email";
  }
}

async function voidInvoice() {
  if (!currentInvNum) return;
  if (!confirm("Void #" + currentInvNum + "? It will be kept in history as VOID.")) return;
  const btn = document.getElementById("btn-delete");
  btn.disabled = true; btn.innerText = "Voiding...";
  document.getElementById("action-err").innerText = "";
  try {
    const res = await fetch("/api/invoice/" + encodeURIComponent(currentInvNum), {
      method: "DELETE", credentials: "same-origin"
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Void failed");
    document.getElementById("action-status").innerText = data.message;
    refreshAll();
  } catch (e) {
    document.getElementById("action-err").innerText = e.message;
  } finally {
    btn.disabled = false; btn.innerText = "Void Selected";
  }
}

checkSession();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    html = MOBILE_HTML.replace("__COMPANY_NAME__", __import__("html").escape(COMPANY_NAME))
    return HTMLResponse(
        content=html,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        },
    )
