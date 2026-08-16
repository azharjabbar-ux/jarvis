# J.A.R.V.I.S — Just A Rather Very Intelligent System
# 🤖 J.A.R.V.I.S — Just A Rather Very Intelligent System
### v2.0 EXTREME | Advanced Personal AI Companion

```
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
   Just A Rather Very Intelligent System v2.0
```

> **JARVIS is a full-stack, autonomous, multi-agent AI companion** — beyond Siri, beyond Alexa.
> It controls your PC inch-by-inch, understands your emotions, manages your life, and grows with you.

---

## 📋 TABLE OF CONTENTS

- [Features](#-features)
- [Architecture](#-architecture)
- [Requirements](#-system-requirements)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Agents](#-agent-system)
- [Voice Commands](#-voice-commands)
- [Security](#-security)
- [Plugins](#-plugins)
- [Development](#-development)
- [Roadmap](#-roadmap)
- [FAQ](#-faq)

---

## ✨ FEATURES

### 🎙️ Voice Intelligence (Beyond Siri)
| Feature | Status |
|---------|--------|
| Custom wake word ("Hey Jarvis") | ✅ |
| Real-time streaming STT (Whisper Large V3) | ✅ |
| Noise cancellation | ✅ |
| Emotion-aware TTS (pitch/speed adapts to mood) | ✅ |
| Voice cloning (custom JARVIS voice) | ✅ |
| Speaker identification | ✅ |
| Multi-language + auto-detect | ✅ |
| Full offline voice processing | ✅ |

### 👁️ Vision & Screen Intelligence
| Feature | Status |
|---------|--------|
| Full screen understanding | ✅ |
| OCR — read any UI element | ✅ |
| Webcam: facial emotion & fatigue detection | ✅ |
| Gesture control (MediaPipe) | ✅ |
| Eye tracking (optional hardware) | ⚙️ |
| Watch & learn user behavior | ✅ |

### 🧠 Memory System (5 Layers)
| Layer | Description |
|-------|-------------|
| Short-term | Current conversation context (50 turns) |
| Long-term | Preferences, goals, interests (Vector DB) |
| Task/Project | Deadlines, ongoing work, assignments |
| Behavioral | Daily routines, app habits, schedules |
| Knowledge | Documents, research, notes |
| Relationship | Friends, family, colleagues |
| Life Timeline | Major events, memories across time |

### 🤖 13 Specialized AI Agents
| Agent | Capabilities |
|-------|-------------|
| 🔵 Coding | Write, debug, test, explain, GitHub push |
| 🟢 Research | Deep web search, paper summarization, fact-check |
| 🟡 Automation | Full PC control, macro recording, RPA |
| 📧 Email | Read, draft, triage, auto-reply, schedule |
| 📅 Calendar | Smart scheduling, conflict detection, reminders |
| 🔒 Security | Auth, threat detection, anomaly alerts |
| 💓 Health | Posture, eye strain, water, break reminders |
| 💰 Finance | Expense tracking, budgets, invoice OCR |
| 📚 Learning | Adaptive tutoring, quizzes, flashcards |
| 🎨 Creative | Image gen (SD-XL), diagrams, video summary |
| 📱 Social | LinkedIn, Twitter, message drafting |
| 🖥️ DevOps | Server monitoring, logs, deploy pipelines |
| 🌐 Web | Browser automation, scraping, form-filling |
| 📲 Device | Phone sync, smart home, wearables |

### 💻 PC Control (Inch-by-Inch)
- ✅ Open/close/switch applications
- ✅ File create/move/copy/rename/delete (with confirmation)
- ✅ Volume, brightness, WiFi, Bluetooth control
- ✅ Multi-monitor support
- ✅ Terminal/CMD/PowerShell automation
- ✅ Browser automation (Chrome/Firefox/Edge)
- ✅ App-specific: VS Code, Excel, Word, Chrome
- ✅ Macro recording & replay
- ✅ Clipboard management
- ✅ Screenshot + annotation

---

## 🏗️ ARCHITECTURE

```
JARVIS/
├── main.py                    # Entry point
├── config.yaml                # Master config
├── requirements.txt           # All dependencies
├── .env                       # Secrets (never commit!)
│
├── core/                      # Master brain & orchestration
├── agents/                    # 13 specialized AI agents
├── memory/                    # 7-layer memory system
├── perception/                # Voice, vision, emotion
├── output/                    # TTS, notifications, briefings
├── automation/                # PC control modules
├── security/                  # Auth, encryption, threats
├── ui/                        # Floating hologram UI
├── plugins/                   # Extensible plugin system
├── llm/                       # Local + cloud LLM routing
├── learning/                  # Adaptive learning engine
├── creative/                  # Image gen, diagrams
├── cross_device/              # Phone, multi-PC sync
├── finance/                   # Expense, budget tracking
└── utils/                     # Shared utilities
```

**Data Flow:**
```
[Wake Word] → [STT] → [Intent Detection] → [Master Brain]
                                                  ↓
                              [Agent Swarm] ← [Decision Engine]
                                  ↓
                    [Execution] → [Memory Update] → [TTS Response]
```

---

## 💻 SYSTEM REQUIREMENTS

### Minimum
| Component | Requirement |
|-----------|-------------|
| OS | Windows 10/11, macOS 12+, Ubuntu 20.04+ |
| CPU | Intel i5 / AMD Ryzen 5 (8th gen+) |
| RAM | 8 GB |
| Storage | 20 GB free |
| Python | 3.10+ |
| Internet | Required for cloud LLM features |

### Recommended (Full EXTREME mode)
| Component | Requirement |
|-----------|-------------|
| CPU | Intel i7/i9 or AMD Ryzen 7/9 |
| RAM | 32 GB |
| GPU | NVIDIA RTX 3080+ (for local LLM + SD-XL) |
| Storage | 100 GB SSD |
| Python | 3.11 |
| Internet | Broadband 50 Mbps+ |

---

## 🚀 INSTALLATION

### Laptop app (GUI + voice) — recommended for your PC

This is the profile for running JARVIS as a desktop companion on Windows, macOS, or Linux (floating UI, mic, screen/PC control). It is separate from the headless Cloud Agent profile.

```bash
# macOS / Linux
git clone https://github.com/azharjabbar-ux/jarvis.git
cd jarvis
bash scripts/setup_laptop.sh
source .venv/bin/activate
# Edit .env — set ANTHROPIC_API_KEY or OPENAI_API_KEY
bash scripts/start_jarvis.sh --mode full
```

```powershell
# Windows
git clone https://github.com/azharjabbar-ux/jarvis.git
cd jarvis
scripts\setup_laptop.bat
.venv\Scripts\activate
# Edit .env — set ANTHROPIC_API_KEY or OPENAI_API_KEY
scripts\start_jarvis.bat --mode full
```

What this installs: `requirements-desktop.txt` (PyQt6 UI, voice stack, OpenCV/OCR, PC automation, cloud LLMs, memory/security). It skips heavy GPU stacks (torch / Whisper local / chromadb / SD-XL / face-recognition); add `requirements.txt` later if you need those.

Check readiness anytime:

```bash
python scripts/check_laptop_env.py
```

| Profile | File | Use when |
|---------|------|----------|
| **Laptop app** | `requirements-desktop.txt` | Your PC with display + mic |
| **Full GPU workstation** | `requirements.txt` | Local Whisper, vectors, SD-XL, fine-tuning |
| **Cloud Agent (headless)** | `.cursor/requirements-core.txt` | Cursor Cloud VMs (CLI only) |

### Manual / full workstation install

### 1. Clone the Repository
```bash
git clone https://github.com/azharjabbar-ux/jarvis.git
cd jarvis
```

### 2. Create Python Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
# Laptop GUI + voice (lighter)
pip install -r requirements-desktop.txt

# Full stack (CPU)
pip install -r requirements.txt

# Full stack with CUDA GPU support
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

### 4. Install System Dependencies

#### Windows
```powershell
# Tesseract OCR
winget install UB-Mannheim.TesseractOCR

# FFmpeg (for audio/video)
winget install Gyan.FFmpeg

# Ollama (local LLM)
winget install Ollama.Ollama
ollama pull llama3:8b
```

#### macOS
```bash
brew install tesseract ffmpeg portaudio
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3:8b
```

#### Ubuntu/Debian
```bash
sudo apt-get install -y tesseract-ocr ffmpeg portaudio19-dev \
    python3-dev libopencv-dev libssl-dev libffi-dev
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3:8b
```

### 5. Configure Environment
```bash
# Copy the example env file
cp .env.example .env

# Edit with your API keys
nano .env      # Linux/Mac
notepad .env   # Windows
```

> **Minimum required:** Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` for cloud LLM.
> Everything else is optional based on which features you use.

### 6. Initialize Data Directories
```bash
python -c "from utils.helpers import init_directories; init_directories()"
```

### 7. Run JARVIS
```bash
# Full mode (voice + UI + all agents)
python main.py

# CLI text mode
python main.py --mode cli

# Debug mode
python main.py --mode debug

# No voice (text only, with UI)
python main.py --no-voice

# Lite mode (low resource)
python main.py --mode lite
```

---

## ⚙️ CONFIGURATION

All settings are in `config.yaml`. Key settings to customize:

```yaml
# Change your preferred LLM
llm:
  local:
    model: "llama3:8b"      # Change to llama3:70b for better quality
  cloud:
    provider: "anthropic"   # Or "openai"

# Set your location for weather
voice:
  stt:
    language: "en-US"       # Change to your language

# Enable/disable features
agents:
  coding:
    enabled: true
  finance:
    enabled: true
    currency: "USD"         # Change to your currency
```

---

## 🎮 USAGE

### Voice Commands (say "Hey Jarvis" first)

#### 🖥️ PC Control
```
"Open VS Code"
"Close Chrome"
"Take a screenshot"
"Set volume to 50%"
"Search for budget report in Documents"
"Move all PDFs from Downloads to Documents"
```

#### 🤖 Coding
```
"Write a Python function to sort a list"
"Debug this code" (with code on screen)
"Push my changes to GitHub"
"Generate unit tests for my project"
"Explain what this code does"
```

#### 🔍 Research
```
"Research the latest AI news"
"Summarize this PDF" (with PDF open)
"Find papers about transformer architecture"
"What's the weather tomorrow?"
```

#### 📅 Productivity
```
"Schedule a meeting tomorrow at 2pm"
"What's on my calendar today?"
"Set a reminder for 3pm to review report"
"Plan my study session for today"
```

#### 💌 Email & Communication
```
"Read my latest emails"
"Draft a reply to John's email"
"Send an email to team@company.com"
"Schedule email for tomorrow morning"
```

#### 🎨 Creative
```
"Generate an image of a sunset over mountains"
"Summarize this YouTube video"
"Create a diagram of my project architecture"
"Write a blog post about AI trends"
```

#### 💰 Finance
```
"Track my expense: $45 lunch"
"Show my spending this month"
"Am I over budget?"
"Scan this receipt" (with receipt visible)
```

### Text Interface
```
You: Hey Jarvis, open VS Code and my last project
JARVIS: Opening VS Code... pulling your latest project from GitHub. Done! Your project is ready.

You: I'm feeling stuck on this bug
JARVIS: Let's figure it out together. Share your screen or paste the code and I'll debug it step by step.
```

---

## 🔒 SECURITY

### Authentication Modes
| Mode | Description |
|------|-------------|
| `none` | No auth (dev/trusted environments) |
| `pin` | 4-8 digit PIN |
| `voice` | Voice biometric (5 enrollment samples) |
| `face` | Face ID via webcam |
| `multi` | Combination of methods |

### Setting up Voice Auth
```bash
python -c "from security.voice_biometric import enroll_user; enroll_user()"
```

### Setting up Face ID
```bash
python -c "from security.face_id import enroll_face; enroll_face()"
```

### Encrypted Memory
All memory is AES-256-GCM encrypted at rest. Keys stored in system keyring.

---

## 🔌 PLUGINS

JARVIS supports a modular plugin system. Available plugins:

| Plugin | Description | Setup Required |
|--------|-------------|----------------|
| spotify | Music control | Spotify account |
| weather | Weather forecasts | OpenWeather API key |
| smart_home | Home automation | Home Assistant |
| telegram | Telegram bot | Bot token |
| whatsapp | WhatsApp messaging | Twilio account |
| stock_tracker | Stock prices | Alpha Vantage key |
| phone_sync | PC-phone bridge | Phone app install |
| wearable | Fitness data | Device API setup |

### Creating a Custom Plugin
```python
# plugins/my_plugin.py
from plugins.plugin_loader import BasePlugin

class MyPlugin(BasePlugin):
    name = "my_plugin"
    version = "1.0.0"
    
    async def initialize(self):
        # Setup code here
        pass
    
    async def execute(self, action: str, payload: dict):
        # Handle plugin actions
        return {"status": "success", "result": "..."}
    
    def get_commands(self):
        return ["my command", "another command"]
```

---

## 🧑‍💻 DEVELOPMENT

### Project Structure
Each module follows this pattern:
```python
class MyModule:
    async def initialize(self): ...   # Boot
    async def execute(self, ...): ... # Main logic
    async def shutdown(self): ...     # Cleanup
```

### Running Tests
```bash
pytest tests/ -v --asyncio-mode=auto
pytest tests/ -v --cov=. --cov-report=html
```

### Adding a New Agent
1. Create `agents/my_agent.py` inheriting from `BaseAgent`
2. Register it in `main.py` → `_initialize_agents()`
3. Add config to `config.yaml` → `agents:`
4. Define intents in `core/intent_detector.py`

### Logging
```python
from utils.logger import setup_logger
logger = setup_logger("MY_MODULE")
logger.info("Module started")
logger.debug("Debug detail")
logger.error("Something failed", exc_info=True)
```

---

## 🗺️ ROADMAP

### v2.1 (Next)
- [ ] Mobile app (Android + iOS)
- [ ] Multi-user support
- [ ] Voice command training / personalization
- [ ] Browser extension for JARVIS in-browser

### v2.5
- [ ] Real-time video call assistance
- [ ] Full smart home hub integration
- [ ] JARVIS API server for third-party apps
- [ ] Fine-tuning on personal data

### v3.0
- [ ] Fully local, zero cloud dependency mode
- [ ] AR/VR interface integration
- [ ] Multi-modal memory (images, audio, video)
- [ ] JARVIS on edge devices (Raspberry Pi)

---

## ❓ FAQ

**Q: Does JARVIS work without internet?**
A: Yes! Core features (voice, PC control, local LLM via Ollama) work fully offline. Cloud features (Claude/GPT-4, ElevenLabs) require internet.

**Q: Is my data private?**
A: All data stays on your machine by default. Cloud features only send what's needed for that request. Enable `privacy_mode: true` in config to disable all cloud features.

**Q: Can JARVIS run on Raspberry Pi?**
A: Lite mode works on Pi 4 (4GB+). Full mode requires a proper PC.

**Q: How do I add more wake words?**
A: Edit `WAKE_WORD_PHRASE` in `.env`. Custom words require Porcupine console training.

**Q: Will JARVIS accidentally delete my files?**
A: JARVIS always confirms before any destructive action. Dangerous paths are blocked by default. The `confirm_delete: true` setting ensures safety.

**Q: How much RAM does JARVIS use?**
A: CLI mode ~500MB. Full mode with local LLM ~8-16GB. With SD-XL image gen ~12-20GB.

---

## 📄 LICENSE

MIT License — Free to use, modify, and distribute.

---

## 🤝 CONTRIBUTING

Pull requests welcome! Please:
1. Fork the repo
2. Create feature branch: `git checkout -b feature/AmazingFeature`
3. Commit changes: `git commit -m 'Add AmazingFeature'`
4. Push branch: `git push origin feature/AmazingFeature`
5. Open Pull Request

---

## 💬 SUPPORT

- 📧 Email: support@jarvis-ai.dev
- 💬 Discord: discord.gg/jarvis-ai
- 🐛 Issues: GitHub Issues tab
- 📖 Docs: docs.jarvis-ai.dev

---

*Built with ❤️ — JARVIS is not just an assistant. It's your AI companion.*