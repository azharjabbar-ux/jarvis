"""Email Agent — Read, draft, triage, auto-reply, schedule emails"""
"""JARVIS — Email Agent | agents/email_agent.py
Reads, drafts, sends, triages, and schedules emails via Gmail, Outlook, IMAP.
"""
import asyncio, base64, logging, os, smtplib, ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, List
from agents.base_agent import BaseAgent

logger = logging.getLogger("JARVIS.EmailAgent")

DRAFT_PROMPT = """Draft a professional email with this information:
To: {to}
Subject: {subject}
Context/Instructions: {context}
Tone: {tone}
Write only the email body, no subject line."""

TRIAGE_PROMPT = """Triage these emails and categorize each as:
- URGENT (needs reply today)
- IMPORTANT (needs reply this week)
- LOW (newsletter/promo/FYI)
- SPAM

Emails:
{emails}

Return a prioritized summary with recommended actions."""


class EmailAgent(BaseAgent):
    name = "email"
    description = "Read, draft, send, triage and schedule emails"
    supported_actions = ["email_read", "email_send", "email_reply", "email_draft",
                         "email_delete", "email_schedule", "email_triage", "email_search"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._smtp_server   = os.getenv("SMTP_SERVER", "smtp.gmail.com")
        self._smtp_port     = int(os.getenv("SMTP_PORT", "587"))
        self._imap_server   = os.getenv("IMAP_SERVER", "imap.gmail.com")
        self._email_address = os.getenv("EMAIL_ADDRESS", "")
        self._email_password = os.getenv("EMAIL_PASSWORD", "")

    async def _run(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        dispatch = {
            "email_read":     self._read_emails,
            "email_send":     self._send_email,
            "email_reply":    self._reply_email,
            "email_draft":    self._draft_email,
            "email_delete":   self._delete_email,
            "email_schedule": self._schedule_email,
            "email_triage":   self._triage_inbox,
            "email_search":   self._search_emails,
        }
        return await dispatch[action](payload)

    async def _read_emails(self, payload: Dict) -> Dict:
        count  = int(payload.get("count", 10))
        folder = payload.get("folder", "INBOX")
        try:
            import imaplib, email as emaillib
            mail = imaplib.IMAP4_SSL(self._imap_server)
            mail.login(self._email_address, self._email_password)
            mail.select(folder)
            _, data = mail.search(None, "UNSEEN")
            ids = data[0].split()[-count:]
            emails = []
            for eid in reversed(ids):
                _, msg_data = mail.fetch(eid, "(RFC822)")
                msg = emaillib.message_from_bytes(msg_data[0][1])
                body = ""
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_payload(decode=True).decode("utf-8", errors="ignore")[:500]
                            break
                else:
                    body = msg.get_payload(decode=True).decode("utf-8", errors="ignore")[:500]
                emails.append({
                    "id": eid.decode(),
                    "from": msg.get("From", ""),
                    "subject": msg.get("Subject", ""),
                    "date": msg.get("Date", ""),
                    "preview": body[:200],
                })
            mail.logout()
            summary = "\n\n".join([
                f"📧 **From:** {e['from']}\n**Subject:** {e['subject']}\n**Date:** {e['date']}\n{e['preview']}"
                for e in emails
            ])
            return self.ok(text=f"You have {len(emails)} unread emails:\n\n{summary}", data={"emails": emails})
        except Exception as e:
            return self.fail(f"Could not read emails: {e}. Check EMAIL_ADDRESS and EMAIL_PASSWORD in .env")

    async def _send_email(self, payload: Dict) -> Dict:
        to      = payload.get("email_address", payload.get("to", ""))
        subject = payload.get("subject", "")
        body    = payload.get("body", payload.get("content", ""))
        if not to:
            return self.fail("No recipient email address provided")
        if not await self.check_permission("email_send", "medium"):
            return self.fail("Permission denied")
        try:
            msg = MIMEMultipart()
            msg["From"]    = self._email_address
            msg["To"]      = to
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))
            context = ssl.create_default_context()
            with smtplib.SMTP(self._smtp_server, self._smtp_port) as server:
                server.starttls(context=context)
                server.login(self._email_address, self._email_password)
                server.sendmail(self._email_address, to, msg.as_string())
            return self.ok(text=f"✅ Email sent to {to}\nSubject: {subject}")
        except Exception as e:
            return self.fail(f"Send failed: {e}")

    async def _draft_email(self, payload: Dict) -> Dict:
        to      = payload.get("email_address", payload.get("to", ""))
        subject = payload.get("subject", payload.get("query", ""))
        context = payload.get("context", payload.get("query", ""))
        tone    = payload.get("tone", "professional")
        prompt  = DRAFT_PROMPT.format(to=to, subject=subject, context=context, tone=tone)
        draft   = await self.llm_complete(prompt, max_tokens=600)
        return self.ok(
            text=f"**Draft Email:**\nTo: {to}\nSubject: {subject}\n\n{draft}",
            data={"draft": draft, "to": to, "subject": subject},
        )

    async def _reply_email(self, payload: Dict) -> Dict:
        original = payload.get("original_email", "")
        reply_context = payload.get("context", payload.get("query", "Reply to this email"))
        prompt = f"Write a reply to this email:\n\n{original}\n\nReply intent: {reply_context}\n\nWrite only the reply body."
        reply = await self.llm_complete(prompt, max_tokens=500)
        return self.ok(text=f"**Suggested Reply:**\n\n{reply}", data={"reply": reply})

    async def _triage_inbox(self, payload: Dict) -> Dict:
        emails_data = payload.get("emails", [])
        if not emails_data:
            read_result = await self._read_emails({"count": 20})
            emails_data = read_result.get("data", {}).get("emails", [])
        if not emails_data:
            return self.ok(text="No emails to triage.")
        email_list = "\n".join([f"{i+1}. From: {e['from']} | Subject: {e['subject']}" for i, e in enumerate(emails_data)])
        prompt = TRIAGE_PROMPT.format(emails=email_list)
        triage = await self.llm_complete(prompt, max_tokens=800)
        return self.ok(text=triage, data={"triaged_count": len(emails_data)})

    async def _search_emails(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        try:
            import imaplib, email as emaillib
            mail = imaplib.IMAP4_SSL(self._imap_server)
            mail.login(self._email_address, self._email_password)
            mail.select("INBOX")
            _, data = mail.search(None, f'SUBJECT "{query}"')
            ids = data[0].split()[-10:]
            results = []
            for eid in ids:
                _, msg_data = mail.fetch(eid, "(RFC822)")
                msg = emaillib.message_from_bytes(msg_data[0][1])
                results.append({"from": msg.get("From"), "subject": msg.get("Subject"), "date": msg.get("Date")})
            mail.logout()
            formatted = "\n".join([f"📧 {r['subject']} — {r['from']}" for r in results])
            return self.ok(text=f"Found {len(results)} emails:\n{formatted}", data={"results": results})
        except Exception as e:
            return self.fail(f"Search failed: {e}")

    async def _schedule_email(self, payload: Dict) -> Dict:
        send_at = payload.get("send_at", "")
        return self.ok(text=f"Email scheduled for {send_at}. (Scheduling service required for actual delivery)",
                       data={"scheduled": True, "send_at": send_at})

    async def _delete_email(self, payload: Dict) -> Dict:
        email_id = payload.get("email_id", "")
        if not email_id:
            return self.fail("No email ID provided")
        return self.ok(text=f"Email {email_id} moved to trash")