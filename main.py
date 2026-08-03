"""JARVIS Entry Point"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        J.A.R.V.I.S - MAIN ENTRY POINT                      ║
║          Just A Rather Very Intelligent System - v2.0 EXTREME               ║
║                     © 2024 | Production Ready Build                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import asyncio
import signal
import logging
import argparse
import threading
import time
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# ─── PATH SETUP ───────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

# ─── ENV LOAD ─────────────────────────────────────────────────────────────────
load_dotenv(ROOT_DIR / ".env")

# ─── LOGGING SETUP (before any module import) ─────────────────────────────────
from utils.logger import setup_logger
logger = setup_logger("JARVIS_MAIN")

# ─── CORE IMPORTS ─────────────────────────────────────────────────────────────
from core.master_brain import MasterBrain
from core.event_bus import EventBus
from core.task_queue import TaskQueue
from core.proactive_engine import ProactiveEngine
from core.personality_engine import PersonalityEngine
from core.decision_engine import DecisionEngine

# ─── PERCEPTION IMPORTS ───────────────────────────────────────────────────────
from perception.wake_word import WakeWordDetector
from perception.voice_input import VoiceInputProcessor
from perception.emotion_detector import EmotionDetector
from perception.face_analyzer import FaceAnalyzer
from perception.screen_reader import ScreenReader
from perception.ambient_listener import AmbientListener
from perception.typing_analyzer import TypingAnalyzer

# ─── OUTPUT IMPORTS ───────────────────────────────────────────────────────────
from output.tts_engine import TTSEngine
from output.response_generator import ResponseGenerator
from output.notification_manager import NotificationManager
from output.briefing_generator import BriefingGenerator

# ─── LLM IMPORTS ──────────────────────────────────────────────────────────────
from llm.cloud_llm import CloudLLM
from llm.local_llm import LocalLLM
from llm.llm_router import LLMRouter

# ─── MEMORY IMPORTS ───────────────────────────────────────────────────────────
from memory.memory_manager import MemoryManager

# ─── SECURITY IMPORTS ─────────────────────────────────────────────────────────
from security.auth_manager import AuthManager
from security.permission_gate import PermissionGate

# ─── UI IMPORTS ───────────────────────────────────────────────────────────────
try:
    from ui.floating_ui import FloatingUI
    UI_AVAILABLE = True
except ImportError:
    logger.warning("UI module not available. Running in CLI mode.")
    UI_AVAILABLE = False

# ─── AGENT IMPORTS ────────────────────────────────────────────────────────────
from agents.coding_agent import CodingAgent
from agents.research_agent import ResearchAgent
from agents.automation_agent import AutomationAgent
from agents.email_agent import EmailAgent
from agents.calendar_agent import CalendarAgent
from agents.security_agent import SecurityAgent
from agents.health_agent import HealthAgent
from agents.finance_agent import FinanceAgent
from agents.learning_agent import LearningAgent
from agents.creative_agent import CreativeAgent
from agents.social_agent import SocialAgent
from agents.devops_agent import DevOpsAgent
from agents.web_agent import WebAgent
from agents.device_agent import DeviceAgent

# ─── PLUGIN IMPORTS ───────────────────────────────────────────────────────────
from plugins.plugin_loader import PluginLoader

# ─── UTILS ────────────────────────────────────────────────────────────────────
from utils.scheduler import JarvisScheduler
from utils.system_info import SystemInfo
from utils.constants import (
    JARVIS_VERSION,
    JARVIS_NAME,
    STARTUP_BANNER,
    SHUTDOWN_MESSAGE,
    MODES
)


# ══════════════════════════════════════════════════════════════════════════════
#                              JARVIS APPLICATION CLASS
# ══════════════════════════════════════════════════════════════════════════════

class JarvisApplication:
    """
    Core JARVIS Application class.
    Manages lifecycle, agent orchestration, perception loop,
    memory, security, UI, and all system integrations.
    """

    def __init__(self, mode: str = "full", cli_only: bool = False, push_to_talk: bool = False):
        self.mode = mode
        self.cli_only = cli_only
        self.push_to_talk = push_to_talk
        self.running = False
        self.initialized = False
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutdown_event = threading.Event()

        logger.info(f"Initializing JARVIS v{JARVIS_VERSION} in [{mode.upper()}] mode...")
        print(STARTUP_BANNER)

    # ─── INITIALIZATION ────────────────────────────────────────────────────────

    async def initialize(self):
        """Full system initialization — boot all modules in correct order."""
        try:
            logger.info("🚀 Beginning JARVIS full system boot sequence...")

            # 1. System Info
            self.system_info = SystemInfo()
            await self.system_info.collect()
            logger.info(f"   System: {self.system_info.summary()}")

            # 2. Event Bus (must be first — everything depends on it)
            self.event_bus = EventBus()
            await self.event_bus.start()
            logger.info("   ✅ Event Bus online")

            # 3. Memory System
            self.memory_manager = MemoryManager()
            await self.memory_manager.initialize()
            logger.info("   ✅ Memory System online")

            # 4. Security & Auth
            self.auth_manager = AuthManager(self.memory_manager)
            self.permission_gate = PermissionGate(self.auth_manager)
            await self.auth_manager.initialize()
            logger.info("   ✅ Security System online")

            # 5. Task Queue
            self.task_queue = TaskQueue(max_workers=16)
            await self.task_queue.start()
            logger.info("   ✅ Task Queue online")

            # 6. Personality & Response
            self.personality_engine = PersonalityEngine(self.memory_manager)
            self.response_generator = ResponseGenerator(self.personality_engine)
            logger.info("   ✅ Personality Engine online")

            # 7. Output Systems
            self.tts_engine = TTSEngine()
            await self.tts_engine.initialize()
            self.notification_manager = NotificationManager()
            self.briefing_generator = BriefingGenerator(self.memory_manager)
            logger.info("   ✅ Output Systems online")

            # 7b. LLM stack (router + cloud + local) — the "brain's" language model
            await self._initialize_llm()
            logger.info("   ✅ LLM Router online")

            # 8. All Agents
            await self._initialize_agents()
            logger.info("   ✅ All Agents online")

            # 9. Master Brain (after agents)
            self.master_brain = MasterBrain(
                agents=self.agents,
                memory=self.memory_manager,
                event_bus=self.event_bus,
                task_queue=self.task_queue,
                personality=self.personality_engine,
                permission_gate=self.permission_gate,
                llm_router=self.llm_router,
            )
            await self.master_brain.initialize()
            logger.info("   ✅ Master Brain online")

            # 10. Decision & Proactive Engine
            self.decision_engine = DecisionEngine(self.master_brain, self.memory_manager)
            self.proactive_engine = ProactiveEngine(
                self.master_brain,
                self.memory_manager,
                self.event_bus
            )
            logger.info("   ✅ Decision & Proactive Engine online")

            # 11. Perception Systems
            await self._initialize_perception()
            logger.info("   ✅ Perception Systems online")

            # 12. Scheduler
            self.scheduler = JarvisScheduler(self.master_brain)
            await self.scheduler.start()
            logger.info("   ✅ Scheduler online")

            # 13. Plugin System
            self.plugin_loader = PluginLoader(self.master_brain, self.event_bus)
            await self.plugin_loader.load_all()
            logger.info("   ✅ Plugin System online")

            # 14. UI (if available and not CLI-only)
            if UI_AVAILABLE and not self.cli_only:
                self.ui = FloatingUI(
                    master_brain=self.master_brain,
                    tts_engine=self.tts_engine,
                    memory=self.memory_manager,
                )
                logger.info("   ✅ Floating UI ready")
            else:
                self.ui = None
                logger.info("   ℹ️  Running in CLI mode")

            self.initialized = True
            logger.info("✅ JARVIS FULLY INITIALIZED — All systems go!")

        except Exception as e:
            logger.critical(f"❌ JARVIS initialization failed: {e}", exc_info=True)
            raise

    async def _initialize_llm(self):
        """Build the LLM stack: cloud (Anthropic Opus by default) + optional local, behind a router."""
        provider = os.getenv("LLM_PROVIDER", "anthropic")
        model    = os.getenv("LLM_MODEL", "")  # empty → provider default (Opus 4.8 for anthropic)

        self.cloud_llm = CloudLLM(provider=provider, model=model or None)
        try:
            await self.cloud_llm.initialize()
        except Exception as e:
            logger.warning(f"   Cloud LLM init warning: {e}")

        # Local LLM is optional (Ollama/LM Studio). Only enable if configured.
        self.local_llm = None
        if os.getenv("ENABLE_LOCAL_LLM", "false").lower() == "true":
            try:
                self.local_llm = LocalLLM(
                    backend=os.getenv("LOCAL_LLM_BACKEND", "ollama"),
                    model=os.getenv("OLLAMA_MODEL", "llama3:8b"),
                )
                await self.local_llm.initialize()
            except Exception as e:
                logger.warning(f"   Local LLM init warning: {e}")
                self.local_llm = None

        self.llm_router = LLMRouter(
            local_llm=self.local_llm,
            cloud_llm=self.cloud_llm,
            prefer_local=os.getenv("PREFER_LOCAL_LLM", "false").lower() == "true",
        )

        if not self.cloud_llm.is_available() and (not self.local_llm or not self.local_llm.is_available()):
            logger.warning(
                "   ⚠️  No LLM backend available — set ANTHROPIC_API_KEY in .env "
                "(or enable a local LLM). JARVIS will run with limited responses."
            )

    async def _initialize_agents(self):
        """Initialize all specialized agents."""
        self.agents = {
            "coding":     CodingAgent(self.memory_manager, self.permission_gate),
            "research":   ResearchAgent(self.memory_manager),
            "automation": AutomationAgent(self.memory_manager, self.permission_gate),
            "email":      EmailAgent(self.memory_manager, self.permission_gate),
            "calendar":   CalendarAgent(self.memory_manager),
            "security":   SecurityAgent(self.memory_manager),
            "health":     HealthAgent(self.memory_manager),
            "finance":    FinanceAgent(self.memory_manager),
            "learning":   LearningAgent(self.memory_manager),
            "creative":   CreativeAgent(self.memory_manager),
            "social":     SocialAgent(self.memory_manager, self.permission_gate),
            "devops":     DevOpsAgent(self.memory_manager, self.permission_gate),
            "web":        WebAgent(self.memory_manager),
            "device":     DeviceAgent(self.memory_manager, self.permission_gate),
        }
        # Wire the LLM router into every agent (agents were constructed without it),
        # then initialize each.
        for name, agent in self.agents.items():
            try:
                agent.llm = self.llm_router
                await agent.initialize()
                logger.debug(f"      Agent [{name}] initialized")
            except Exception as e:
                logger.warning(f"      Agent [{name}] init warning: {e}")

    async def _initialize_perception(self):
        """Initialize all perception modules."""
        self.emotion_detector = EmotionDetector(self.memory_manager)
        self.screen_reader = ScreenReader()
        self.typing_analyzer = TypingAnalyzer(self.memory_manager)

        # Voice & Wake Word
        self.wake_word_detector = WakeWordDetector(
            callback=self._on_wake_word,
            sensitivity=float(os.getenv("WAKE_WORD_SENSITIVITY", "0.7"))
        )

        self.voice_input = VoiceInputProcessor(
            emotion_detector=self.emotion_detector,
            language=os.getenv("VOICE_LANGUAGE", "en-US")
        )
        # Load the STT backend (Whisper → faster-whisper → speech_recognition fallback).
        # Without this the transcriber has no backend and every recording is dropped.
        try:
            await self.voice_input.initialize()
        except Exception as e:
            logger.warning(f"   Voice input init warning: {e}")

        # Face analyzer (optional — needs webcam)
        if os.getenv("ENABLE_FACE_ANALYSIS", "true").lower() == "true":
            self.face_analyzer = FaceAnalyzer(
                emotion_detector=self.emotion_detector,
                memory=self.memory_manager
            )
        else:
            self.face_analyzer = None

        # Ambient listener
        self.ambient_listener = AmbientListener(
            callback=self._on_ambient_event,
            master_brain=self.master_brain
        )

    # ─── STARTUP ──────────────────────────────────────────────────────────────

    async def start(self):
        """Start all JARVIS systems and enter the main event loop."""
        if not self.initialized:
            await self.initialize()

        self.running = True
        logger.info("🟢 JARVIS is now ACTIVE and listening...")

        # Authenticate user on startup
        auth_success = await self._authenticate_user()
        if not auth_success:
            logger.warning("Authentication failed. Running in limited mode.")

        # Morning/startup briefing
        await self._deliver_startup_briefing()

        # Start background tasks
        tasks = [
            asyncio.create_task(self._perception_loop()),
            asyncio.create_task(self._proactive_loop()),
            asyncio.create_task(self._health_monitor_loop()),
            asyncio.create_task(self._memory_sync_loop()),
            asyncio.create_task(self._event_loop_runner()),
        ]

        # Start UI if available
        if self.ui:
            ui_task = asyncio.create_task(self.ui.run_async())
            tasks.append(ui_task)

        # Interaction loop: push-to-talk takes priority, else text CLI.
        if self.push_to_talk:
            tasks.append(asyncio.create_task(self._push_to_talk_loop()))
        elif self.cli_only or not UI_AVAILABLE:
            tasks.append(asyncio.create_task(self._cli_interaction_loop()))

        if self.push_to_talk:
            logger.info("🎙️  Push-to-talk ready — press Enter to speak, or type a command.")
        else:
            logger.info("🎙️  Say 'Hey Jarvis' or type your command...")

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("JARVIS tasks cancelled — shutting down...")
        except Exception as e:
            logger.error(f"Runtime error: {e}", exc_info=True)
        finally:
            await self.shutdown()

    # ─── PERCEPTION LOOP ──────────────────────────────────────────────────────

    async def _perception_loop(self):
        """Continuous perception: voice, face, screen, typing."""
        logger.info("👁️  Perception loop started")
        await self.wake_word_detector.start()

        while self.running:
            try:
                # Face analysis tick
                if self.face_analyzer:
                    face_data = await self.face_analyzer.analyze_frame()
                    if face_data and face_data.get("fatigue_level") == "high":
                        await self._handle_fatigue_alert(face_data)

                # Screen awareness tick (every 30s)
                screen_context = await self.screen_reader.get_active_context()
                await self.memory_manager.behavioral.update_screen_context(screen_context)

                await asyncio.sleep(0.5)

            except Exception as e:
                logger.debug(f"Perception loop tick error: {e}")
                await asyncio.sleep(1)

    async def _on_wake_word(self):
        """Called when 'Hey Jarvis' is detected."""
        logger.info("🎤 Wake word detected!")
        await self.tts_engine.speak("Yes?", tone="attentive")

        try:
            # Listen for voice command
            voice_result = await self.voice_input.listen(timeout=10)
            if voice_result and voice_result.get("text"):
                text = voice_result["text"]
                emotion = voice_result.get("emotion", "neutral")
                logger.info(f"Voice command: '{text}' | Emotion: {emotion}")
                await self._process_input(text, source="voice", emotion=emotion)
        except Exception as e:
            logger.error(f"Voice processing error: {e}")
            await self.tts_engine.speak("Sorry, I didn't catch that. Try again?")

    async def _on_ambient_event(self, event_type: str, data: dict):
        """Handle ambient events (phone ring, notification, etc.)."""
        await self.event_bus.publish(f"ambient.{event_type}", data)

    # ─── PROACTIVE LOOP ───────────────────────────────────────────────────────

    async def _proactive_loop(self):
        """Proactive suggestions, reminders, wellness nudges."""
        logger.info("🔮 Proactive engine loop started")
        while self.running:
            try:
                suggestions = await self.proactive_engine.generate_suggestions()
                for suggestion in suggestions:
                    await self._deliver_suggestion(suggestion)
                await asyncio.sleep(60)  # Check every minute
            except Exception as e:
                logger.debug(f"Proactive loop error: {e}")
                await asyncio.sleep(60)

    async def _deliver_suggestion(self, suggestion: dict):
        """Deliver a proactive suggestion to user."""
        message = suggestion.get("message", "")
        urgency = suggestion.get("urgency", "low")
        if urgency == "high":
            await self.tts_engine.speak(message)
            self.notification_manager.notify("JARVIS", message, urgent=True)
        else:
            self.notification_manager.notify("JARVIS", message)

    # ─── HEALTH MONITOR ───────────────────────────────────────────────────────

    async def _health_monitor_loop(self):
        """Monitor user health signals and system health."""
        logger.info("💓 Health monitor loop started")
        while self.running:
            try:
                health_agent = self.agents.get("health")
                if health_agent:
                    report = await health_agent.check_user_wellness()
                    if report.get("alert"):
                        await self.tts_engine.speak(report["alert_message"])
                await asyncio.sleep(300)  # Every 5 minutes
            except Exception as e:
                logger.debug(f"Health monitor error: {e}")
                await asyncio.sleep(300)

    # ─── MEMORY SYNC LOOP ─────────────────────────────────────────────────────

    async def _memory_sync_loop(self):
        """Periodically sync and compress memory."""
        logger.info("🧠 Memory sync loop started")
        while self.running:
            try:
                await self.memory_manager.sync_and_compress()
                await asyncio.sleep(600)  # Every 10 minutes
            except Exception as e:
                logger.debug(f"Memory sync error: {e}")
                await asyncio.sleep(600)

    # ─── EVENT LOOP ───────────────────────────────────────────────────────────

    async def _event_loop_runner(self):
        """Process events from the event bus."""
        logger.info("⚡ Event loop runner started")
        async for event in self.event_bus.subscribe_all():
            if not self.running:
                break
            try:
                await self.master_brain.handle_event(event)
            except Exception as e:
                logger.debug(f"Event handler error: {e}")

    # ─── CLI LOOP ─────────────────────────────────────────────────────────────

    async def _cli_interaction_loop(self):
        """Text-based CLI interaction for headless/debug mode."""
        logger.info("⌨️  CLI interaction loop started")
        print("\n" + "="*60)
        print("  JARVIS CLI Mode — Type your command (or 'exit' to quit)")
        print("="*60 + "\n")

        while self.running:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: input("You: ").strip()
                )
                if not user_input:
                    continue
                if user_input.lower() in ("exit", "quit", "bye", "shutdown"):
                    await self.tts_engine.speak("Goodbye! See you soon.")
                    await self.shutdown()
                    break
                await self._process_input(user_input, source="text")
            except (EOFError, KeyboardInterrupt):
                break
            except Exception as e:
                logger.error(f"CLI loop error: {e}")

    # ─── PUSH-TO-TALK LOOP ────────────────────────────────────────────────────

    async def _push_to_talk_loop(self):
        """
        Push-to-talk interaction: press Enter to capture one spoken command,
        or type a message directly. Proves the full loop end to end:
        (Enter) → STT → LLM → TTS,  and  (text) → LLM → TTS.
        """
        logger.info("🎙️  Push-to-talk loop started")
        print("\n" + "=" * 62)
        print("  JARVIS — Push-to-Talk")
        print("  • Press ENTER on an empty line to speak a command")
        print("  • Or type a message and press ENTER to send it as text")
        print("  • Type 'exit' to quit")
        print("=" * 62 + "\n")

        loop = asyncio.get_event_loop()
        while self.running:
            try:
                user_input = await loop.run_in_executor(
                    None, lambda: input("You (Enter=speak) > ").strip()
                )

                if user_input.lower() in ("exit", "quit", "bye", "shutdown"):
                    await self.tts_engine.speak("Goodbye! See you soon.")
                    await self.shutdown()
                    break

                if user_input:
                    # Typed text command.
                    await self._process_input(user_input, source="text")
                    continue

                # Empty line → capture voice.
                print("🎤 Listening... (speak now)")
                voice_result = await self.voice_input.listen(timeout=10)
                text = (voice_result or {}).get("text", "").strip()
                if not text:
                    print("   (didn't catch anything — try again)\n")
                    continue
                emotion = voice_result.get("emotion", "neutral")
                print(f"🗣️  You said: \"{text}\"  [emotion: {emotion}]")
                await self._process_input(text, source="voice", emotion=emotion)

            except (EOFError, KeyboardInterrupt):
                break
            except Exception as e:
                logger.error(f"Push-to-talk loop error: {e}", exc_info=True)

    # ─── INPUT PROCESSING ─────────────────────────────────────────────────────

    async def _process_input(self, text: str, source: str = "text", emotion: str = "neutral"):
        """
        Central input handler.
        Routes text/voice input through Master Brain for full processing.
        """
        try:
            # Detect typing emotion if text
            if source == "text":
                emotion = await self.emotion_detector.detect_from_text(text)

            # Update emotional context in memory
            await self.memory_manager.short_term.set("current_emotion", emotion)
            await self.memory_manager.short_term.set("last_input_source", source)

            # Send to Master Brain
            response = await self.master_brain.process(
                input_text=text,
                source=source,
                emotion=emotion,
                screen_context=await self.screen_reader.get_active_context()
            )

            if response:
                # Text output
                print(f"\nJARVIS: {response.get('text', '')}\n")

                # Voice output
                if response.get("speak"):
                    await self.tts_engine.speak(
                        response["speak"],
                        emotion=emotion,
                        tone=response.get("tone", "friendly")
                    )

                # Actions
                if response.get("actions"):
                    for action in response["actions"]:
                        await self._execute_action(action)

                # Store in memory
                await self.memory_manager.short_term.add_turn(
                    user=text,
                    assistant=response.get("text", ""),
                    emotion=emotion
                )

        except Exception as e:
            logger.error(f"Input processing error: {e}", exc_info=True)
            await self.tts_engine.speak("I ran into an issue. Let me try again.")

    async def _execute_action(self, action: dict):
        """Execute a structured action from Master Brain response."""
        action_type = action.get("type")
        payload = action.get("payload", {})
        agent_name = action.get("agent")

        # Security check
        if not await self.permission_gate.check(action):
            await self.tts_engine.speak("I need your permission to do that. Shall I proceed?")
            return

        # Route to agent
        agent = self.agents.get(agent_name)
        if agent:
            result = await agent.execute(action_type, payload)
            logger.info(f"Action [{action_type}] result: {result.get('status')}")
        else:
            logger.warning(f"No agent found for: {agent_name}")

    # ─── AUTHENTICATION ───────────────────────────────────────────────────────

    async def _authenticate_user(self) -> bool:
        """Authenticate user via voice, face, or PIN."""
        auth_mode = os.getenv("AUTH_MODE", "none")
        if auth_mode == "none":
            return True

        await self.tts_engine.speak("Welcome back. Please authenticate.")
        try:
            result = await self.auth_manager.authenticate(mode=auth_mode)
            if result["success"]:
                user_name = result.get("user_name", "")
                await self.tts_engine.speak(f"Identity confirmed. Welcome, {user_name}!")
                return True
            else:
                await self.tts_engine.speak("Authentication failed.")
                return False
        except Exception as e:
            logger.error(f"Auth error: {e}")
            return False

    # ─── STARTUP BRIEFING ─────────────────────────────────────────────────────

    async def _deliver_startup_briefing(self):
        """Deliver personalized startup briefing."""
        try:
            should_brief = os.getenv("STARTUP_BRIEFING", "true").lower() == "true"
            if not should_brief:
                return

            briefing = await self.briefing_generator.generate_startup_briefing()
            if briefing:
                await self.tts_engine.speak(briefing, tone="warm")
                print(f"\nJARVIS: {briefing}\n")
        except Exception as e:
            logger.debug(f"Briefing error: {e}")

    # ─── HANDLE FATIGUE ───────────────────────────────────────────────────────

    async def _handle_fatigue_alert(self, face_data: dict):
        """React to detected user fatigue."""
        fatigue_msg = "You seem tired. Want me to play some calm music and dim your screen?"
        self.notification_manager.notify("JARVIS Health", fatigue_msg)
        await self.tts_engine.speak(fatigue_msg)

    # ─── SHUTDOWN ─────────────────────────────────────────────────────────────

    async def shutdown(self):
        """Graceful full system shutdown."""
        if not self.running:
            return

        self.running = False
        logger.info("🔴 JARVIS shutdown sequence initiated...")

        try:
            # Save memory state
            await self.memory_manager.save_all()
            logger.info("   Memory saved ✅")

            # Stop agents
            for name, agent in self.agents.items():
                try:
                    await agent.shutdown()
                except Exception:
                    pass
            logger.info("   Agents stopped ✅")

            # Stop scheduler
            await self.scheduler.stop()

            # Stop task queue
            await self.task_queue.stop()

            # Stop event bus
            await self.event_bus.stop()

            # Stop wake word
            await self.wake_word_detector.stop()

            # Stop UI
            if self.ui:
                await self.ui.stop()

            logger.info("✅ JARVIS shutdown complete.")
            print(SHUTDOWN_MESSAGE)

        except Exception as e:
            logger.error(f"Shutdown error: {e}", exc_info=True)

        self._shutdown_event.set()

    def handle_signal(self, signum, frame):
        """Handle OS signals for graceful shutdown."""
        logger.info(f"Signal {signum} received. Initiating shutdown...")
        if self.loop:
            asyncio.run_coroutine_threadsafe(self.shutdown(), self.loop)


# ══════════════════════════════════════════════════════════════════════════════
#                                    CLI ARGS
# ══════════════════════════════════════════════════════════════════════════════

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="JARVIS — Advanced Personal AI Companion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  full     — All features (voice + UI + agents)  [default]
  cli      — Text only, no UI
  debug    — Verbose logging, no auth
  lite     — Minimal agents, low resource usage
  server   — Headless API server mode

Examples:
  python main.py
  python main.py --mode cli
  python main.py --mode debug --no-voice
  python main.py --mode lite
        """
    )
    parser.add_argument("--mode", choices=MODES, default="full", help="Runtime mode")
    parser.add_argument("--push-to-talk", "--ptt", dest="push_to_talk", action="store_true",
                        help="Press Enter to speak a command (voice), or type text. No wake word.")
    parser.add_argument("--no-voice", action="store_true", help="Disable voice input/output")
    parser.add_argument("--no-ui", action="store_true", help="Disable floating UI")
    parser.add_argument("--no-auth", action="store_true", help="Skip authentication")
    parser.add_argument("--no-briefing", action="store_true", help="Skip startup briefing")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--version", action="version", version=f"JARVIS v{JARVIS_VERSION}")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#                                    ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_arguments()

    # Apply arg overrides to env
    if args.no_voice:
        os.environ["ENABLE_VOICE"] = "false"
    if args.no_auth:
        os.environ["AUTH_MODE"] = "none"
    if args.no_briefing:
        os.environ["STARTUP_BRIEFING"] = "false"
    if args.debug:
        os.environ["LOG_LEVEL"] = "DEBUG"
        logging.getLogger().setLevel(logging.DEBUG)

    # Push-to-talk implies a console interaction loop (no floating UI needed).
    cli_only = args.mode == "cli" or args.no_ui or args.push_to_talk or not UI_AVAILABLE

    # Build app
    app = JarvisApplication(mode=args.mode, cli_only=cli_only, push_to_talk=args.push_to_talk)

    # Signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, app.handle_signal)
    signal.signal(signal.SIGTERM, app.handle_signal)

    # Run async event loop
    try:
        app.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(app.loop)
        app.loop.run_until_complete(app.start())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down...")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        try:
            pending = asyncio.all_tasks(app.loop)
            for task in pending:
                task.cancel()
            app.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            app.loop.close()
        except Exception:
            pass
        logger.info("Event loop closed.")


if __name__ == "__main__":
    main()