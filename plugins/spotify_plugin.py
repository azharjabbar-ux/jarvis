"""Spotify Plugin — Playback control, mood-based playlists"""
"""JARVIS — Spotify Plugin | plugins/spotify_plugin.py
Full Spotify playback control, mood-based playlists, lyrics, and recommendations.
"""
import asyncio, logging, os
from typing import Any, Dict, List, Optional
from plugins.plugin_loader import BasePlugin

logger = logging.getLogger("JARVIS.SpotifyPlugin")


class SpotifyPlugin(BasePlugin):
    name        = "spotify"
    version     = "2.0.0"
    description = "Full Spotify control — play, pause, search, mood playlists, now playing"
    author      = "JARVIS Core"
    requires    = ["spotipy"]

    # Mood → Spotify seed genres/energy mapping
    MOOD_PLAYLISTS = {
        "happy":      {"seed_genres": "pop,happy",    "energy": 0.8, "valence": 0.9},
        "sad":        {"seed_genres": "acoustic,sad", "energy": 0.3, "valence": 0.2},
        "focused":    {"seed_genres": "study,ambient","energy": 0.4, "valence": 0.5},
        "energetic":  {"seed_genres": "edm,workout",  "energy": 0.95,"valence": 0.8},
        "relaxed":    {"seed_genres": "chill,lofi",   "energy": 0.25,"valence": 0.6},
        "stressed":   {"seed_genres": "classical,calm","energy":0.2, "valence": 0.5},
        "motivated":  {"seed_genres": "rock,motivation","energy":0.85,"valence":0.75},
        "romantic":   {"seed_genres": "romance,pop",  "energy": 0.5, "valence": 0.7},
    }

    def __init__(self):
        super().__init__()
        self._sp = None
        self._client_id     = os.getenv("SPOTIFY_CLIENT_ID", "")
        self._client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "")
        self._redirect_uri  = os.getenv("SPOTIFY_REDIRECT_URI", "http://localhost:8888/callback")
        self._username      = os.getenv("SPOTIFY_USERNAME", "")
        self._current_track = None

    async def initialize(self) -> bool:
        if not self._client_id or not self._client_secret:
            logger.info("Spotify: no credentials configured — skipping")
            return False
        try:
            import spotipy
            from spotipy.oauth2 import SpotifyOAuth
            auth = SpotifyOAuth(
                client_id=self._client_id,
                client_secret=self._client_secret,
                redirect_uri=self._redirect_uri,
                scope="user-modify-playback-state user-read-playback-state user-read-currently-playing playlist-read-private",
                username=self._username,
                open_browser=False,
            )
            self._sp = spotipy.Spotify(auth_manager=auth)
            # Test connection
            self._sp.current_user()
            logger.info("Spotify connected ✅")
            return True
        except Exception as e:
            logger.warning(f"Spotify init failed: {e}")
            return False

    def get_commands(self) -> List[str]:
        return ["play", "pause music", "skip song", "next song", "previous song",
                "what's playing", "volume up", "volume down", "shuffle",
                "play mood music", "play playlist", "search music", "add to queue"]

    async def execute(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._stats["calls"] += 1
        query   = payload.get("query", payload.get("text", ""))
        track   = payload.get("track", "")
        handlers = {
            "play":          self._play,
            "pause":         self._pause,
            "skip":          self._next_track,
            "previous":      self._prev_track,
            "now_playing":   self._now_playing,
            "volume":        self._set_volume,
            "shuffle":       self._toggle_shuffle,
            "mood_music":    self._mood_playlist,
            "search":        self._search,
            "queue":         self._add_to_queue,
            "handle_command": self._handle_command,
        }
        handler = handlers.get(action, self._handle_command)
        try:
            return await handler(payload)
        except Exception as e:
            return self.fail(str(e))

    async def _handle_command(self, payload: Dict) -> Dict:
        text = payload.get("text", "").lower()
        if any(w in text for w in ["pause", "stop music"]):
            return await self._pause(payload)
        if any(w in text for w in ["skip", "next"]):
            return await self._next_track(payload)
        if any(w in text for w in ["previous", "back"]):
            return await self._prev_track(payload)
        if "what's playing" in text or "now playing" in text:
            return await self._now_playing(payload)
        if any(m in text for m in self.MOOD_PLAYLISTS):
            mood = next(m for m in self.MOOD_PLAYLISTS if m in text)
            return await self._mood_playlist({"mood": mood})
        if "play" in text:
            query = text.replace("play", "").strip()
            return await self._play({"query": query})
        return self.fail("Command not recognized")

    async def _play(self, payload: Dict) -> Dict:
        query = payload.get("query", payload.get("track", ""))
        loop  = asyncio.get_event_loop()
        if query:
            try:
                results = await loop.run_in_executor(
                    None, lambda: self._sp.search(q=query, limit=1, type="track")
                )
                items = results.get("tracks", {}).get("items", [])
                if not items:
                    return self.fail(f"No results for: {query}")
                uri   = items[0]["uri"]
                name  = items[0]["name"]
                artist = items[0]["artists"][0]["name"]
                await loop.run_in_executor(None, lambda: self._sp.start_playback(uris=[uri]))
                self._current_track = f"{name} — {artist}"
                return self.ok(f"▶️ Playing: {name} by {artist}",
                               {"track": name, "artist": artist, "uri": uri})
            except Exception as e:
                return self.fail(f"Play failed: {e}")
        else:
            try:
                await loop.run_in_executor(None, self._sp.start_playback)
                return self.ok("▶️ Playback resumed")
            except Exception as e:
                return self.fail(str(e))

    async def _pause(self, payload: Dict) -> Dict:
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._sp.pause_playback)
            return self.ok("⏸️ Paused")
        except Exception as e:
            return self.fail(str(e))

    async def _next_track(self, payload: Dict) -> Dict:
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._sp.next_track)
            return self.ok("⏭️ Skipped to next track")
        except Exception as e:
            return self.fail(str(e))

    async def _prev_track(self, payload: Dict) -> Dict:
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._sp.previous_track)
            return self.ok("⏮️ Previous track")
        except Exception as e:
            return self.fail(str(e))

    async def _now_playing(self, payload: Dict) -> Dict:
        try:
            loop    = asyncio.get_event_loop()
            current = await loop.run_in_executor(None, self._sp.current_playback)
            if not current or not current.get("item"):
                return self.ok("Nothing playing right now.")
            item    = current["item"]
            name    = item["name"]
            artist  = item["artists"][0]["name"]
            album   = item["album"]["name"]
            progress = current["progress_ms"] // 1000
            duration = item["duration_ms"] // 1000
            pct      = int(progress / duration * 100)
            self._current_track = f"{name} — {artist}"
            return self.ok(
                f"🎵 Now playing: **{name}** by {artist}\n"
                f"Album: {album} | Progress: {progress//60}:{progress%60:02d} / "
                f"{duration//60}:{duration%60:02d} ({pct}%)",
                {"track": name, "artist": artist, "album": album, "progress_pct": pct},
            )
        except Exception as e:
            return self.fail(str(e))

    async def _set_volume(self, payload: Dict) -> Dict:
        level = int(payload.get("amount", payload.get("level", 50)))
        level = max(0, min(100, level))
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: self._sp.volume(level))
            return self.ok(f"🔊 Spotify volume: {level}%")
        except Exception as e:
            return self.fail(str(e))

    async def _toggle_shuffle(self, payload: Dict) -> Dict:
        state = payload.get("state", True)
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: self._sp.shuffle(state))
            return self.ok(f"🔀 Shuffle {'on' if state else 'off'}")
        except Exception as e:
            return self.fail(str(e))

    async def _mood_playlist(self, payload: Dict) -> Dict:
        mood     = payload.get("mood", "relaxed")
        settings = self.MOOD_PLAYLISTS.get(mood, self.MOOD_PLAYLISTS["relaxed"])
        try:
            loop = asyncio.get_event_loop()
            recs = await loop.run_in_executor(None, lambda: self._sp.recommendations(
                seed_genres=settings["seed_genres"].split(","),
                limit=20,
                target_energy=settings["energy"],
                target_valence=settings["valence"],
            ))
            uris = [t["uri"] for t in recs.get("tracks", [])]
            if not uris:
                return self.fail(f"No tracks found for mood: {mood}")
            await loop.run_in_executor(None, lambda: self._sp.start_playback(uris=uris))
            return self.ok(f"🎵 Playing {mood} mood music ({len(uris)} tracks)",
                           {"mood": mood, "track_count": len(uris)})
        except Exception as e:
            return self.fail(str(e))

    async def _search(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        if not query:
            return self.fail("No search query provided")
        try:
            loop    = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None, lambda: self._sp.search(q=query, limit=5, type="track,artist,playlist")
            )
            tracks  = results.get("tracks", {}).get("items", [])
            formatted = "\n".join([f"🎵 {t['name']} — {t['artists'][0]['name']}" for t in tracks[:5]])
            return self.ok(f"Search results for '{query}':\n{formatted}",
                           {"tracks": [{"name": t["name"], "artist": t["artists"][0]["name"], "uri": t["uri"]} for t in tracks]})
        except Exception as e:
            return self.fail(str(e))

    async def _add_to_queue(self, payload: Dict) -> Dict:
        query = payload.get("query", "")
        try:
            loop    = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, lambda: self._sp.search(q=query, limit=1, type="track"))
            items   = results.get("tracks", {}).get("items", [])
            if not items:
                return self.fail(f"No track found: {query}")
            uri  = items[0]["uri"]
            name = items[0]["name"]
            await loop.run_in_executor(None, lambda: self._sp.add_to_queue(uri))
            return self.ok(f"➕ Added to queue: {name}")
        except Exception as e:
            return self.fail(str(e))

    async def get_status(self) -> Dict:
        status = await super().get_status()
        status["current_track"] = self._current_track
        status["connected"]     = self._sp is not None
        return status