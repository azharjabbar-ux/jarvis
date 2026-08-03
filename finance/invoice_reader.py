"""Invoice Reader — OCR invoices and extract data"""
"""JARVIS — Invoice Reader | finance/invoice_reader.py
OCR and parse invoices/receipts from images or PDFs into structured data.
"""
import asyncio, json, logging, os, re, time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
logger = logging.getLogger("JARVIS.InvoiceReader")


@dataclass
class ParsedInvoice:
    vendor: str = ""
    invoice_number: str = ""
    date: str = ""
    due_date: str = ""
    subtotal: float = 0.0
    tax: float = 0.0
    total: float = 0.0
    currency: str = "INR"
    line_items: List[Dict] = field(default_factory=list)
    raw_text: str = ""
    source_file: str = ""
    confidence: float = 0.0
    payment_status: str = "unpaid"

    def to_dict(self) -> dict:
        return {"vendor": self.vendor, "number": self.invoice_number, "date": self.date,
                "total": self.total, "currency": self.currency,
                "line_items": self.line_items, "confidence": round(self.confidence, 2)}


class InvoiceReader:
    """
    Intelligent invoice and receipt OCR + parser.

    Extraction methods:
    1. Cloud Vision (Claude/GPT-4V) — highest accuracy
    2. Tesseract OCR + regex         — free, local
    3. pdfplumber                    — for PDF invoices
    4. Direct text                   — if already text/HTML

    Extracts:
    - Vendor name, logo detection
    - Invoice/receipt number
    - Date and due date
    - Line items (description, qty, unit price, total)
    - Subtotal, tax breakdown, grand total
    - Currency detection
    - Payment terms
    """

    def __init__(self, multimodal_llm=None, expense_tracker=None, data_dir: str = "data"):
        self.vision          = multimodal_llm
        self.expense_tracker = expense_tracker
        self._invoices: List[ParsedInvoice] = []
        self._save_dir = os.path.join(data_dir, "finance", "invoices")
        self._stats    = {"parsed": 0, "errors": 0, "auto_logged": 0}
        os.makedirs(self._save_dir, exist_ok=True)

    async def read(self, source: Any, auto_log_expense: bool = True) -> ParsedInvoice:
        """
        Read and parse an invoice from various sources.
        source: image path | PDF path | URL | raw text | bytes
        """
        raw_text = ""

        if isinstance(source, str) and os.path.exists(source):
            ext = os.path.splitext(source)[1].lower()
            if ext == ".pdf":
                raw_text = await self._extract_from_pdf(source)
            elif ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"):
                raw_text = await self._extract_from_image(source)
            else:
                with open(source, "r", errors="ignore") as f:
                    raw_text = f.read()
        elif isinstance(source, bytes):
            raw_text = await self._extract_from_image_bytes(source)
        elif isinstance(source, str):
            raw_text = source

        if not raw_text:
            self._stats["errors"] += 1
            return ParsedInvoice(raw_text="", confidence=0.0)

        invoice = await self._parse_text(raw_text)
        invoice.source_file = str(source)[:100] if isinstance(source, str) else "bytes"
        invoice.raw_text    = raw_text[:2000]

        self._invoices.append(invoice)
        self._stats["parsed"] += 1

        # Auto-log as expense
        if auto_log_expense and self.expense_tracker and invoice.total > 0:
            desc = f"Invoice: {invoice.vendor}" if invoice.vendor else "Invoice payment"
            await self.expense_tracker.add(
                description=desc,
                amount=invoice.total,
                currency=invoice.currency,
                date_str=invoice.date or None,
                vendor=invoice.vendor,
            )
            self._stats["auto_logged"] += 1
            logger.info(f"Auto-logged invoice expense: {invoice.currency} {invoice.total:.2f} from {invoice.vendor}")

        return invoice

    # ── TEXT EXTRACTION ───────────────────────────────────────────────────────

    async def _extract_from_image(self, image_path: str) -> str:
        # Try vision LLM first (most accurate)
        if self.vision and self.vision.is_available():
            result = await self.vision.analyze_document(image_path)
            return result
        # Fallback: Tesseract OCR
        return await self._tesseract_ocr(image_path)

    async def _extract_from_image_bytes(self, data: bytes) -> str:
        if self.vision and self.vision.is_available():
            result = await self.vision.extract_text_from_image(data)
            return result
        tmp = f"/tmp/jarvis_invoice_{int(time.time())}.jpg"
        with open(tmp, "wb") as f:
            f.write(data)
        text = await self._tesseract_ocr(tmp)
        try:
            os.remove(tmp)
        except Exception:
            pass
        return text

    async def _tesseract_ocr(self, image_path: str) -> str:
        try:
            import pytesseract
            from PIL import Image
            loop = asyncio.get_event_loop()
            img  = Image.open(image_path)
            text = await loop.run_in_executor(None, lambda: pytesseract.image_to_string(img))
            return text
        except ImportError:
            logger.warning("pytesseract not installed: pip install pytesseract Pillow")
            return ""
        except Exception as e:
            logger.warning(f"OCR error: {e}")
            return ""

    async def _extract_from_pdf(self, pdf_path: str) -> str:
        try:
            import pdfplumber
            loop = asyncio.get_event_loop()
            def _extract():
                text_parts = []
                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages[:5]:
                        t = page.extract_text()
                        if t:
                            text_parts.append(t)
                return "\n".join(text_parts)
            return await loop.run_in_executor(None, _extract)
        except ImportError:
            # Fallback: PyPDF2
            try:
                import PyPDF2
                loop = asyncio.get_event_loop()
                def _pypdf():
                    with open(pdf_path, "rb") as f:
                        reader = PyPDF2.PdfReader(f)
                        return "\n".join(page.extract_text() or "" for page in reader.pages[:5])
                return await loop.run_in_executor(None, _pypdf)
            except ImportError:
                logger.warning("No PDF library. Install: pip install pdfplumber")
                return ""

    # ── PARSING ───────────────────────────────────────────────────────────────

    async def _parse_text(self, text: str) -> ParsedInvoice:
        """Parse raw text into structured invoice data."""
        invoice = ParsedInvoice(raw_text=text)

        # Try LLM parsing first (most accurate)
        if self.vision and hasattr(self.vision, 'llm') and self.vision.llm:
            return await self._llm_parse(text, invoice)

        # Regex parsing fallback
        return self._regex_parse(text, invoice)

    async def _llm_parse(self, text: str, invoice: ParsedInvoice) -> ParsedInvoice:
        """Use LLM to extract structured data from invoice text."""
        from llm.prompt_templates import JARVIS_BASE_SYSTEM
        prompt = f"""Extract invoice data from this text. Return ONLY valid JSON:

{{
  "vendor": "company name",
  "invoice_number": "INV-001 or receipt number",
  "date": "YYYY-MM-DD",
  "due_date": "YYYY-MM-DD or null",
  "currency": "INR/USD/EUR etc",
  "subtotal": 0.0,
  "tax": 0.0,
  "total": 0.0,
  "line_items": [{{"description":"item","qty":1,"unit_price":0,"total":0}}],
  "payment_status": "paid/unpaid"
}}

Invoice text:
{text[:3000]}"""

        try:
            if hasattr(self.vision, '_llm') and self.vision._llm:
                result = await self.vision._llm.complete(prompt, max_tokens=800, temperature=0.1)
            else:
                return self._regex_parse(text, invoice)

            match = re.search(r'\{[\s\S]*\}', result)
            if match:
                data = json.loads(match.group())
                invoice.vendor         = data.get("vendor", "")
                invoice.invoice_number = data.get("invoice_number", "")
                invoice.date           = data.get("date", "")
                invoice.due_date       = data.get("due_date", "")
                invoice.currency       = data.get("currency", "INR")
                invoice.subtotal       = float(data.get("subtotal", 0))
                invoice.tax            = float(data.get("tax", 0))
                invoice.total          = float(data.get("total", 0))
                invoice.line_items     = data.get("line_items", [])
                invoice.payment_status = data.get("payment_status", "unpaid")
                invoice.confidence     = 0.92
        except Exception as e:
            logger.debug(f"LLM parse error: {e}")
            return self._regex_parse(text, invoice)
        return invoice

    def _regex_parse(self, text: str, invoice: ParsedInvoice) -> ParsedInvoice:
        """Regex-based invoice parsing fallback."""
        text_clean = text.replace(",", "")

        # Total amount — try multiple patterns
        for pattern in [
            r'(?:grand\s+total|total\s+amount|amount\s+due|total)[:\s]+([₹$€£]?\s*\d+(?:\.\d{1,2})?)',
            r'(?:total)[:\s]*([₹$€£]?\s*\d{3,}(?:\.\d{1,2})?)',
            r'([₹$€£])\s*(\d{2,8}(?:\.\d{1,2})?)\s*(?:/|-|$)',
        ]:
            match = re.search(pattern, text_clean, re.IGNORECASE)
            if match:
                groups = [g for g in match.groups() if g]
                for g in groups:
                    try:
                        val = float(re.sub(r'[₹$€£\s]', '', g))
                        if val > 0:
                            invoice.total = val
                            break
                    except ValueError:
                        pass
            if invoice.total > 0:
                break

        # Tax
        tax_match = re.search(r'(?:gst|vat|tax|sgst|cgst)[:\s]+([₹$€£]?\s*\d+(?:\.\d{1,2})?)',
                               text_clean, re.IGNORECASE)
        if tax_match:
            try:
                invoice.tax = float(re.sub(r'[₹$€£\s]', '', tax_match.group(1)))
            except ValueError:
                pass

        # Date
        for dp in [r'(\d{2}[/-]\d{2}[/-]\d{4})', r'(\d{4}[/-]\d{2}[/-]\d{2})',
                    r'(\d{1,2}\s+\w+\s+\d{4})']:
            date_match = re.search(dp, text)
            if date_match:
                invoice.date = date_match.group(1)
                break

        # Currency
        for sym, code in {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP"}.items():
            if sym in text:
                invoice.currency = code
                break

        # Invoice number
        inv_match = re.search(r'(?:invoice|receipt|bill|order)\s*(?:no\.?|#|number)?[:\s]*([A-Z0-9-]{4,20})',
                               text, re.IGNORECASE)
        if inv_match:
            invoice.invoice_number = inv_match.group(1)

        # Vendor (first capitalized line or "from:")
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if lines:
            first_line = lines[0]
            if len(first_line) < 60 and first_line[0].isupper():
                invoice.vendor = first_line

        invoice.confidence = 0.6 if invoice.total > 0 else 0.2
        return invoice

    def get_all_invoices(self) -> List[Dict]:
        return [inv.to_dict() for inv in self._invoices]

    def get_stats(self) -> dict:
        return {**self._stats, "invoices_parsed": len(self._invoices)}

    def __repr__(self):
        return f"<InvoiceReader parsed={self._stats['parsed']}>"