"""Constants — App-wide constants, banners, version info"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — CONSTANTS                                        ║
║                utils/constants.py                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path

# ── VERSION ───────────────────────────────────────────────────────────────────
JARVIS_VERSION       = "2.0.0"
JARVIS_BUILD_DATE    = "2025-01"
JARVIS_NAME          = "JARVIS"
JARVIS_FULL_NAME     = "Just A Rather Very Intelligent System"

# ── RUNTIME MODES ─────────────────────────────────────────────────────────────
MODES = ["full", "cli", "debug", "lite", "server"]

# ── BANNERS ───────────────────────────────────────────────────────────────────
STARTUP_BANNER = r"""
   ____.  _____ __________ ____   ____.___  _________
  |    | /  _  \\______   \\   \ /   /|   |/   _____/
  |    |/  /_\  \|       _/ \   Y   / |   |\_____  \
/\__|    /    |    \    |   \ \     /  |   |/        \
\________\____|__  /____|_  /  \___/   |___/_______  /
                 \/       \/                       \/
        J.A.R.V.I.S  —  Just A Rather Very Intelligent System
"""

SHUTDOWN_MESSAGE = "JARVIS is offline. Goodbye."

# ── PATHS ─────────────────────────────────────────────────────────────────────
ROOT_DIR             = Path(__file__).parent.parent.resolve()
DATA_DIR             = ROOT_DIR / "data"
LOGS_DIR             = DATA_DIR / "logs"
AUDIT_DIR            = DATA_DIR / "audit_logs"
MEMORY_DIR           = DATA_DIR / "memory_store"
VECTORDB_DIR         = DATA_DIR / "vectordb"
TEMP_DIR             = DATA_DIR / "temp"
FINANCE_DIR          = DATA_DIR / "finance"
LEARNING_DIR         = DATA_DIR / "learning"
CREATIVE_DIR         = DATA_DIR / "creative"
FINE_TUNING_DIR      = DATA_DIR / "fine_tuning"
MODELS_DIR           = ROOT_DIR / "models"
ASSETS_DIR           = ROOT_DIR / "assets"
CONFIG_FILE          = ROOT_DIR / "config.yaml"
USER_PROFILE_FILE    = DATA_DIR / "user_profile.json"

# Create all data directories
for _dir in (DATA_DIR, LOGS_DIR, AUDIT_DIR, MEMORY_DIR, VECTORDB_DIR,
             TEMP_DIR, FINANCE_DIR, LEARNING_DIR, CREATIVE_DIR,
             FINE_TUNING_DIR, MODELS_DIR, ASSETS_DIR,
             CREATIVE_DIR / "images", CREATIVE_DIR / "audio", CREATIVE_DIR / "diagrams",
             FINANCE_DIR / "invoices", FINANCE_DIR / "reports"):
    _dir.mkdir(parents=True, exist_ok=True)

# ── TIMING ────────────────────────────────────────────────────────────────────
DEFAULT_LLM_TIMEOUT_SEC      = 30.0
DEFAULT_API_TIMEOUT_SEC      = 10.0
DEFAULT_PLUGIN_TIMEOUT_SEC   = 15.0
SESSION_TIMEOUT_SEC          = 28800       # 8 hours
CACHE_TTL_SHORT_SEC          = 300         # 5 min
CACHE_TTL_MEDIUM_SEC         = 3600        # 1 hour
CACHE_TTL_LONG_SEC           = 86400       # 24 hours

# ── LLM ───────────────────────────────────────────────────────────────────────
DEFAULT_CLOUD_MODEL          = "claude-sonnet-4-5"
DEFAULT_LOCAL_MODEL          = "llama3:8b"
DEFAULT_VISION_MODEL         = "claude-opus-4-5"
DEFAULT_MAX_TOKENS           = 2048
DEFAULT_TEMPERATURE          = 0.7
MAX_HISTORY_TURNS            = 20
CONTEXT_WINDOW_DEFAULT       = 8192
MONTHLY_COST_LIMIT_USD       = 20.0

# ── VOICE ─────────────────────────────────────────────────────────────────────
DEFAULT_WAKE_WORD             = "Hey JARVIS"
DEFAULT_WAKE_WORD_ALT         = "JARVIS"
STT_LANGUAGE                  = "en-IN"
STT_SAMPLE_RATE               = 16000
TTS_DEFAULT_RATE              = 175       # words per minute
TTS_DEFAULT_PITCH             = 1.0
VOICE_CONFIDENCE_THRESHOLD    = 0.75
RECORDING_SILENCE_SEC         = 1.5

# ── MEMORY ────────────────────────────────────────────────────────────────────
SHORT_TERM_MAX_TURNS          = 50
LONG_TERM_MAX_ENTRIES         = 10000
MEMORY_COMPRESSION_THRESHOLD  = 1000
EMBEDDING_DIM                 = 1536
VECTOR_SIMILARITY_THRESHOLD   = 0.75
MEMORY_IMPORTANCE_THRESHOLD   = 0.5

# ── SECURITY ──────────────────────────────────────────────────────────────────
MAX_FAILED_AUTH_ATTEMPTS      = 5
LOCKOUT_DURATION_MIN          = 30
VAULT_AUTO_LOCK_MIN           = 15
PBKDF2_ITERATIONS             = 600_000
MIN_PASSWORD_LENGTH           = 8
SESSION_SECRET_BYTES          = 32
AUDIT_RETENTION_DAYS          = 90

# ── HEALTH & WELLNESS ─────────────────────────────────────────────────────────
DEFAULT_STEPS_GOAL            = 10000
DEFAULT_WATER_ML              = 2000
DEFAULT_SLEEP_HOURS           = 8
BREAK_REMINDER_INTERVAL_MIN   = 45
EYE_STRAIN_INTERVAL_MIN       = 20
POSTURE_REMINDER_MIN          = 60
HYDRATION_REMINDER_MIN        = 90

# ── SCHEDULER ─────────────────────────────────────────────────────────────────
PROACTIVE_CHECK_INTERVAL_SEC  = 300       # 5 minutes
WEATHER_REFRESH_MIN           = 10
CALENDAR_SYNC_MIN             = 5
STOCK_REFRESH_SEC             = 60
WEARABLE_SYNC_MIN             = 5
BRIEFING_MORNING_HOUR         = 7
BRIEFING_EVENING_HOUR         = 20

# ── AGENT ROUTING ─────────────────────────────────────────────────────────────
AGENT_KEYWORDS: dict = {
    "coding":       ["code", "function", "debug", "python", "javascript", "bug", "error", "script",
                     "class", "algorithm", "git", "compile", "syntax", "stack trace", "api"],
    "research":     ["search", "find", "what is", "explain", "how does", "why", "who is",
                     "summary", "article", "news", "facts", "information about"],
    "email":        ["email", "send mail", "draft email", "reply", "inbox", "cc", "bcc", "subject"],
    "calendar":     ["schedule", "meeting", "appointment", "remind", "calendar", "event",
                     "book", "at what time", "tomorrow", "next week", "free slot"],
    "automation":   ["open", "click", "type", "screenshot", "run", "launch", "automate",
                     "execute", "macro", "download", "move file", "copy file"],
    "health":       ["health", "tired", "break", "drink water", "exercise", "steps",
                     "sleep", "posture", "eye strain", "wellness", "fitbit", "calories"],
    "finance":      ["expense", "money", "spent", "cost", "budget", "invoice", "salary",
                     "paid", "receipt", "tax", "savings", "₹", "$", "stock"],
    "learning":     ["learn", "study", "quiz", "flashcard", "course", "skill", "tutorial",
                     "practice", "improve", "teach", "explain how"],
    "creative":     ["generate image", "create image", "draw", "diagram", "mindmap",
                     "music", "design", "video summary", "document", "presentation"],
    "devops":       ["deploy", "docker", "server", "kubernetes", "ci/cd", "logs",
                     "container", "cloud", "aws", "gcp", "azure", "nginx", "ssh"],
    "security":     ["password", "vault", "threat", "phishing", "malware", "breach",
                     "secure", "encrypt", "vpn", "2fa", "suspicious"],
}

# ── EMOTION MAPPING ───────────────────────────────────────────────────────────
EMOTION_VOICE_ADJUSTMENTS: dict = {
    "happy":     {"pitch": 1.1,  "rate": 1.05, "volume": 1.0},
    "sad":       {"pitch": 0.9,  "rate": 0.90, "volume": 0.85},
    "excited":   {"pitch": 1.15, "rate": 1.15, "volume": 1.05},
    "stressed":  {"pitch": 1.0,  "rate": 0.92, "volume": 0.95},
    "angry":     {"pitch": 0.95, "rate": 0.88, "volume": 0.90},
    "focused":   {"pitch": 1.0,  "rate": 1.0,  "volume": 0.90},
    "tired":     {"pitch": 0.92, "rate": 0.88, "volume": 0.85},
    "neutral":   {"pitch": 1.0,  "rate": 1.0,  "volume": 1.0},
}

# ── SUPPORTED LANGUAGES ───────────────────────────────────────────────────────
SUPPORTED_LANGUAGES = ["en", "hi", "te", "ta", "kn", "ml", "bn", "mr", "gu",
                        "es", "fr", "de", "zh", "ja", "ko", "ar", "pt", "ru"]

# ── FILE CATEGORIES ───────────────────────────────────────────────────────────
FILE_CATEGORY_EXTENSIONS: dict = {
    "documents": [".pdf", ".doc", ".docx", ".txt", ".md", ".odt", ".rtf"],
    "images":    [".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".bmp"],
    "videos":    [".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm"],
    "audio":     [".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a"],
    "code":      [".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs"],
    "archives":  [".zip", ".tar", ".gz", ".rar", ".7z"],
    "data":      [".csv", ".xlsx", ".json", ".xml", ".sql"],
}

# ── NETWORK ───────────────────────────────────────────────────────────────────
REMOTE_CONTROL_PORT   = 7777
MULTI_PC_SYNC_PORT    = 47778
DISCOVERY_PORT        = 47777
LAN_ONLY_DEFAULT      = True

# ── LEARNING / GAMIFICATION ───────────────────────────────────────────────────
XP_PER_CARD_CORRECT   = 5
XP_PER_QUIZ_QUESTION  = 15
XP_PER_MILESTONE      = 200
XP_PER_STREAK_DAY     = 10
STREAK_FREEZE_ALLOWED = 1
SM2_INITIAL_EASE      = 2.5
SM2_MIN_EASE          = 1.3

# ── CREATIVE ──────────────────────────────────────────────────────────────────
DEFAULT_IMAGE_WIDTH   = 1024
DEFAULT_IMAGE_HEIGHT  = 1024
MAX_IMAGE_SIZE_MB     = 5
DIAGRAM_OUTPUT_FORMAT = "mermaid"

# ── ENVIRONMENT VARIABLE KEYS (reference only) ────────────────────────────────
ENV_KEYS = {
    "anthropic":     "ANTHROPIC_API_KEY",
    "openai":        "OPENAI_API_KEY",
    "google":        "GOOGLE_GEMINI_API_KEY",
    "groq":          "GROQ_API_KEY",
    "spotify":       "SPOTIFY_CLIENT_ID",
    "weather":       "OPENWEATHER_API_KEY",
    "telegram":      "TELEGRAM_BOT_TOKEN",
    "whatsapp":      "TWILIO_ACCOUNT_SID",
    "pushover":      "PUSHOVER_API_TOKEN",
    "pushbullet":    "PUSHBULLET_API_KEY",
    "stability":     "STABILITY_API_KEY",
    "fitbit":        "FITBIT_ACCESS_TOKEN",
    "home_assistant":"HOME_ASSISTANT_URL",
    "encryption":    "ENCRYPTION_KEY",
    "sync_key":      "JARVIS_SYNC_KEY",
    "remote_pin":    "REMOTE_PIN",
}