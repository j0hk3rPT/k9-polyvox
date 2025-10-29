import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from google import genai
from google.genai import types

from function_call_manager import admin_tools, get_base_tools
from system_prompts import personas
from prompt_builder import build_persona_instructions
from tool_builder import build_function_tools


@dataclass
class _QueuedAction:
    name: str
    enqueued_at: float
    source: str = "perform_action"
    action_id: str = ""


class RealtimeClient:
    """Realtime client powered by Google Gemini Live API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        function_call_manager,
        audio_manager,
        action_manager,
    ) -> None:
        self.api_key = api_key
        self.model = model

        self.function_call_manager = function_call_manager
        self.audio_manager = audio_manager
        self.action_manager = action_manager

        self.is_shutdown = False
        self.client: Optional[genai.Client] = None
        self.session: Optional[Any] = None  # AsyncSession from Gemini
        self._event_task: Optional[asyncio.Task] = None
        self._outgoing_audio_task: Optional[asyncio.Task] = None
        self._action_worker_task: Optional[asyncio.Task] = None

        # Conversation state
        self.isReceivingAudio = False
        self.isDetectingUserSpeech = False
        self._available_actions_cache: List[str] = []

        self._queued_actions: "asyncio.Queue[_QueuedAction]" = asyncio.Queue()
        self._current_action_task: Optional[asyncio.Task] = None
        self._audio_idle_event = asyncio.Event()
        self._audio_idle_event.set()
        self._action_completion_events: Dict[str, asyncio.Event] = {}

        self.persona = None
        self.first_response_event = asyncio.Event()
        self._touch_activity()

        # Response state tracking
        self._response_active = False
        self._pending_awareness_request = None
        self._last_awareness_time = 0
        self._awareness_debounce = 1.5

        # Gemini client initialization
        self.client = genai.Client(api_key=self.api_key)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close the realtime session and stop all background tasks."""
        self.is_shutdown = True

        await self._cancel_current_action(reason="shutdown")
        await self._drain_action_queue(reason="shutdown")
        self._audio_idle_event.set()

        for task in (self._event_task, self._outgoing_audio_task, self._action_worker_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._event_task = None
        self._outgoing_audio_task = None
        self._action_worker_task = None
        self._current_action_task = None

        if self.session:
            try:
                # Close the Gemini session if it has a close method
                if hasattr(self.session, 'close'):
                    await self.session.close()
            except Exception as e:
                print(f"[RealtimeClient] Error closing session: {e}")
            self.session = None

        # Reset state
        self._response_active = False
        self._pending_awareness_request = None
        self.isReceivingAudio = False
        self.isDetectingUserSpeech = False
        self.last_user_speech_time = 0.0

        print("[RealtimeClient] Session closed.")

    async def update_session(self, persona: str = "Vektor Pulsecheck") -> None:
        """Send persona-specific instructions and tools to the model."""
        if not self.function_call_manager:
            raise RuntimeError("FunctionCallManager not configured before update_session.")
        if not self.session:
            raise RuntimeError("Realtime session is not connected.")

        character_by_name = {char["name"]: char for char in personas}
        if persona not in character_by_name:
            raise ValueError(f"Unknown persona '{persona}'")

        self.persona = character_by_name[persona]

        available_actions = self.action_manager.get_available_actions()
        self._available_actions_cache = list(available_actions)

        print(f"[RealtimeClient] Session updated for persona '{persona}' with voice '{self.persona['voice']}'.")

    async def reconnect(self, persona: str, persona_object: Optional[Dict[str, Any]] = None) -> None:
        """Tear down and re-establish the realtime connection."""
        print(f"[RealtimeClient] ===== RECONNECT CALLED: persona={persona} =====")
        try:
            print("[RealtimeClient] Closing old session...")
            await self.close()
            print("[RealtimeClient] Old session closed.")

            print("[RealtimeClient] Interrupting playback before reconnect...")
            self.audio_manager.interrupt_playback(reason="reconnect")

            print("[RealtimeClient] Stopping audio streams...")
            self.audio_manager.stop_streams()

            await asyncio.sleep(0.2)

            print("[RealtimeClient] Connecting new session...")
            await self.connect()
            print("[RealtimeClient] New session connected.")

            print("[RealtimeClient] Starting audio streams...")
            self.audio_manager.start_streams()

            if persona_object and (existing := next((p for p in personas if p["name"] == persona_object["name"]), None)):
                print(f"[RealtimeClient] Updating existing persona: {persona_object['name']}")
                existing.update(persona_object)
            elif persona_object:
                print(f"[RealtimeClient] Adding new persona: {persona_object['name']}")
                personas.append(persona_object)

            print(f"[RealtimeClient] Updating session with persona: {persona}")
            await self.update_session(persona)
            print("[RealtimeClient] Session updated.")

            print("[RealtimeClient] Sending awareness...")
            await self.send_awareness()
            print("[RealtimeClient] Awareness sent. Reconnect complete.")
        except Exception as exc:
            print(f"[RealtimeClient] ERROR in reconnect: {exc}")
            import traceback
            traceback.print_exc()
            try:
                self.audio_manager.start_streams()
            except:
                pass
            raise

    # ------------------------------------------------------------------
    # Messaging helpers
    # ------------------------------------------------------------------

    @property
    def has_active_response(self) -> bool:
        """Backward compatibility property for action_manager."""
        return self._response_active

    async def send_awareness(self) -> None:
        """Request initial awareness status when waking up."""
        now = time.time()
        if now - self._last_awareness_time < self._awareness_debounce:
            print("[RealtimeClient] Debouncing awareness request (too soon)")
            return

        if self._response_active:
            print("[RealtimeClient] Response active, queueing awareness request")
            self._pending_awareness_request = now
            return

        await self._do_send_awareness()

    async def _do_send_awareness(self) -> None:
        """Actually send the awareness request."""
        if not self.session:
            return
        await asyncio.sleep(0.1)
        print("[RealtimeClient] Sending awareness wake-up request...")
        await self.send_text_message("Please call get_awareness_status to get your current status.")
        self.action_manager.state.last_awareness_event_time = time.time()
        self._last_awareness_time = time.time()

    async def force_response(self, instructions: str = "Respond out loud to what just happened.") -> None:
        """Inject stimulus via awareness status and trigger response."""
        if not self.action_manager or not self.action_manager.state:
            return

        self.action_manager.state.pending_stimulus = instructions
        print(f"[RealtimeClient] Forcing response with stimulus: {instructions}")

        await self.send_awareness()

    async def make_out_of_band_request(self, request: str, topic: str = "self_motivation") -> None:
        """Send a request message to the agent."""
        print(f"[RealtimeClient] Making out-of-band request: {request}")
        await self.send_text_message(request)

    async def send_text_message(self, text: str) -> None:
        """Send a text message to the session."""
        if not self.session:
            raise RuntimeError("Cannot send message: session not connected")

        try:
            print(f"[RealtimeClient] Sending message: {text}")
            # Use send_client_content for turn-based text messages
            await self.session.send_client_content(text=text)
        except Exception as exc:
            print(f"[RealtimeClient] Error sending message: {exc}")
            if "not connected" in str(exc).lower():
                self.session = None
            raise

    async def send_image_and_request_response(self, image_path: str) -> None:
        """Send an image to the session."""
        if not self.session:
            return
        try:
            with open(image_path, "rb") as f:
                image_data = f.read()

            # Create a Blob for the image
            image_blob = types.Blob(data=image_data, mime_type="image/jpeg")

            # Send using send_client_content with media
            await self.session.send_client_content(media=image_blob)
        except Exception as exc:
            print(f"[RealtimeClient] Error sending image: {exc}")

    async def wait_for_first_response(self, timeout: Optional[float] = None) -> None:
        """Wait for the first response from the model."""
        if not self.first_response_event.is_set():
            if timeout:
                await asyncio.wait_for(self.first_response_event.wait(), timeout)
            else:
                await self.first_response_event.wait()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Establish the realtime session and start background tasks."""
        self.is_shutdown = False
        print("[RealtimeClient] Connecting via Gemini Live API...")

        # Get persona configuration
        character_by_name = {char["name"]: char for char in personas}
        # Use first persona or default
        default_persona_name = list(character_by_name.keys())[0] if character_by_name else "Default"
        self.persona = character_by_name.get(default_persona_name, {"name": "Default", "voice": "Puck"})

        # Build instructions and tools
        available_actions = self.action_manager.get_available_actions()
        self._available_actions_cache = list(available_actions)
        instructions = build_persona_instructions(self.persona, available_actions, personas)
        tools = build_function_tools(
            self.function_call_manager,
            self.persona["name"],
            available_actions,
            personas,
            get_base_tools,
            admin_tools
        )

        # Map persona voice to Gemini voice
        # Available Gemini voices: Puck, Charon, Kore, Fenrir, Aoede, Leda, Orus, Zephyr
        voice_mapping = {
            "ash": "Aoede",
            "ballad": "Puck",
            "echo": "Kore",
            "alloy": "Charon",
            "sage": "Leda",
            "shimmer": "Orus",
            "verse": "Zephyr",
            "coral": "Fenrir",
        }
        gemini_voice = voice_mapping.get(self.persona.get("voice", "Puck"), "Puck")

        # Configure the session
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=instructions,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=gemini_voice
                    )
                )
            ),
            tools=self._convert_tools_to_gemini_format(tools) if tools else None
        )

        # Connect to the session
        self.session = await self.client.aio.live.connect(model=self.model, config=config).__aenter__()
        print(f"[RealtimeClient] Connected to Gemini Live API with voice '{gemini_voice}'.")

        # Start background tasks
        self._event_task = asyncio.create_task(self._dispatch_session_events())
        self._outgoing_audio_task = asyncio.create_task(self.process_outgoing_audio())
        self._audio_idle_event.set()
        self._action_worker_task = asyncio.create_task(self._run_action_worker())

    def _convert_tools_to_gemini_format(self, tool_specs: List[Dict[str, Any]]) -> List[types.Tool]:
        """Convert tool specification dictionaries to Gemini Tool format."""
        gemini_tools = []
        for spec in tool_specs:
            try:
                gemini_tool = types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=spec.get('name', ''),
                            description=spec.get('description', ''),
                            parameters=spec.get('parameters', {})
                        )
                    ]
                )
                gemini_tools.append(gemini_tool)
            except Exception as e:
                print(f"[RealtimeClient] Error converting tool {spec.get('name', 'unknown')}: {e}")
                continue
        return gemini_tools

    async def _dispatch_session_events(self) -> None:
        """Listen for and handle events from the Gemini session."""
        if not self.session:
            return
        print("[RealtimeClient] Listening for session events...")
        try:
            async for response in self.session.receive():
                try:
                    await self._handle_session_event(response)
                except Exception as event_exc:
                    print(f"[RealtimeClient] Error handling event: {event_exc}")
        except asyncio.CancelledError:
            print("[RealtimeClient] Event loop cancelled.")
            raise
        except Exception as exc:
            print(f"[RealtimeClient] Error in event loop: {exc}")
            if "not connected" in str(exc).lower():
                self.session = None

    async def _handle_session_event(self, response: Any) -> None:
        """Handle incoming events from Gemini."""
        # Handle audio data
        if hasattr(response, 'data') and response.data is not None:
            await self._handle_audio_event(response)

        # Handle server content (turn complete, tool calls, etc.)
        if hasattr(response, 'server_content') and response.server_content:
            server_content = response.server_content

            # Check for turn complete
            if hasattr(server_content, 'turn_complete') and server_content.turn_complete:
                await self._handle_turn_complete()

            # Check for tool calls
            if hasattr(server_content, 'model_turn') and server_content.model_turn:
                model_turn = server_content.model_turn
                if hasattr(model_turn, 'parts'):
                    for part in model_turn.parts:
                        if hasattr(part, 'function_call') and part.function_call:
                            await self._handle_tool_call(part.function_call)

        # Handle text responses
        if hasattr(response, 'text') and response.text:
            print(f"[RealtimeClient] Assistant: {response.text}")
            self._set_first_response()

    async def _handle_audio_event(self, response: Any) -> None:
        """Handle incoming audio from the model."""
        if not self.isReceivingAudio:
            self.isReceivingAudio = True
            self.last_model_audio_time = time.time()

            if self._audio_idle_event.is_set():
                print("[RealtimeClient] Model audio starting; pausing action dispatch.")
                self._audio_idle_event.clear()

            if hasattr(self.audio_manager, "last_user_audio_chunk_time"):
                gap_ms = (time.time() - self.audio_manager.last_user_audio_chunk_time) * 1000
                print(f"[LAT] user->first_model_audio: {gap_ms:.1f} ms")

            self._response_active = True
            self._set_first_response()

        try:
            # Queue the audio data for playback
            self.audio_manager.queue_audio(response.data)
            self.last_model_audio_time = time.time()
        except Exception as exc:
            print(f"[RealtimeClient] Error queuing audio: {exc}")

    async def _handle_turn_complete(self) -> None:
        """Handle turn completion event."""
        if self.action_manager.isTalkingMovement:
            asyncio.create_task(self.action_manager.stop_talking())

        self.isReceivingAudio = False
        self.last_model_audio_time = time.time()

        # Wait for playback to complete
        if hasattr(self.audio_manager, "wait_for_playback_idle"):
            try:
                await self.audio_manager.wait_for_playback_idle(timeout=3.0)
            except asyncio.TimeoutError:
                print("[RealtimeClient] Timeout waiting for playback.")

        self._audio_idle_event.set()
        self._response_active = False
        print("[RealtimeClient] Turn completed.")

        # Process pending awareness request
        if self._pending_awareness_request:
            print("[RealtimeClient] Processing queued awareness request")
            self._pending_awareness_request = None
            await self._do_send_awareness()

    async def _handle_tool_call(self, function_call: Any) -> None:
        """Handle function/tool call from the model."""
        try:
            func_name = function_call.name
            func_args = function_call.args if hasattr(function_call, 'args') else {}
            func_id = function_call.id if hasattr(function_call, 'id') else ""

            print(f"[RealtimeClient] Tool call: {func_name}({func_args})")

            # Call the function through function_call_manager
            if hasattr(self.function_call_manager, func_name):
                handler = getattr(self.function_call_manager, func_name)
                result = await handler(**func_args) if asyncio.iscoroutinefunction(handler) else handler(**func_args)
            else:
                result = json.dumps({"error": f"Unknown function: {func_name}"})

            # Send the tool response back
            if func_id:
                await self.session.send_tool_response(
                    tool_call_id=func_id,
                    response={"result": result}
                )
        except Exception as exc:
            print(f"[RealtimeClient] Error handling tool call: {exc}")

    # ------------------------------------------------------------------
    # Audio streaming to the model
    # ------------------------------------------------------------------

    async def process_outgoing_audio(self) -> None:
        """Process outgoing audio from the queue and send to the model."""
        if not self.audio_manager:
            return
        print("[RealtimeClient] Starting outgoing audio processing...")
        audio_sent_count = 0

        while not self.is_shutdown:
            try:
                if not self.session:
                    # Drain queue while disconnected
                    try:
                        while not self.audio_manager.outgoing_data_queue.empty():
                            self.audio_manager.outgoing_data_queue.get_nowait()
                            self.audio_manager.outgoing_data_queue.task_done()
                    except:
                        pass
                    await asyncio.sleep(0.5)
                    continue

                try:
                    resampled_bytes = await asyncio.wait_for(
                        self.audio_manager.outgoing_data_queue.get(),
                        timeout=0.01,
                    )
                except asyncio.TimeoutError:
                    continue

                # Send audio to Gemini using send_realtime_input
                audio_blob = types.Blob(
                    data=resampled_bytes,
                    mime_type="audio/pcm;rate=16000"
                )
                await self.session.send_realtime_input(audio=audio_blob)

                self.audio_manager.outgoing_data_queue.task_done()
                audio_sent_count += 1

                if audio_sent_count % 100 == 1:
                    print(f"[RealtimeClient] Sent {audio_sent_count} audio chunks, queue: {self.audio_manager.outgoing_data_queue.qsize()}")

            except Exception as exc:
                error_str = str(exc).lower()
                if "not connected" in error_str:
                    print(f"[RealtimeClient] Connection lost: {exc}")
                    self.session = None
                    await asyncio.sleep(1)
                else:
                    print(f"[RealtimeClient] Error in process_outgoing_audio: {exc}")
                    await asyncio.sleep(0.1)

    # ------------------------------------------------------------------
    # Action queue management
    # ------------------------------------------------------------------

    async def enqueue_action(self, action_name: str, *, source: str = "perform_action", wait_for_completion: bool = True) -> str:
        """Enqueue an action and optionally wait for completion."""
        action = (action_name or "").strip()
        if not action:
            return json.dumps({"status": "ignored", "reason": "empty_action"})

        action_id = f"{action}_{time.time()}_{id(self)}"

        completion_event = None
        if wait_for_completion:
            completion_event = asyncio.Event()
            self._action_completion_events[action_id] = completion_event

        item = _QueuedAction(name=action, enqueued_at=time.time(), source=source, action_id=action_id)
        await self._queued_actions.put(item)
        print(f"[RealtimeClient] Queued action '{action}' from {source}")

        if wait_for_completion and completion_event:
            print(f"[RealtimeClient] Waiting for action '{action}' to complete...")
            try:
                await asyncio.wait_for(completion_event.wait(), timeout=30.0)
                print(f"[RealtimeClient] Action '{action}' completed")
                return json.dumps({"status": "completed", "action": action})
            except asyncio.TimeoutError:
                print(f"[RealtimeClient] Action '{action}' timed out")
                return json.dumps({"status": "timeout", "action": action})
            finally:
                if action_id in self._action_completion_events:
                    del self._action_completion_events[action_id]
        else:
            return json.dumps({"status": "queued", "action": action, "action_id": action_id})

    async def _run_action_worker(self) -> None:
        """Background worker that executes queued actions."""
        print("[RealtimeClient] Action worker started.")
        try:
            while not self.is_shutdown:
                try:
                    item = await asyncio.wait_for(self._queued_actions.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break

                if self.is_shutdown:
                    self._queued_actions.task_done()
                    break

                try:
                    await self._audio_idle_event.wait()
                    if self.is_shutdown:
                        break

                    print(f"[RealtimeClient] Executing action '{item.name}'")
                    self._current_action_task = asyncio.create_task(
                        self.action_manager.perform_action(item.name)
                    )

                    try:
                        await self._current_action_task
                        print(f"[RealtimeClient] Action '{item.name}' finished")

                        if item.action_id and item.action_id in self._action_completion_events:
                            self._action_completion_events[item.action_id].set()
                    except asyncio.CancelledError:
                        print(f"[RealtimeClient] Action '{item.name}' cancelled")
                        if item.action_id and item.action_id in self._action_completion_events:
                            self._action_completion_events[item.action_id].set()
                        raise
                    finally:
                        self._current_action_task = None
                except asyncio.CancelledError:
                    self._queued_actions.task_done()
                    break
                except Exception as exc:
                    print(f"[RealtimeClient] Error running action '{item.name}': {exc}")
                finally:
                    self._queued_actions.task_done()
        finally:
            print("[RealtimeClient] Action worker stopped.")

    async def _cancel_current_action(self, *, reason: str) -> None:
        """Cancel the currently executing action."""
        if self._current_action_task and not self._current_action_task.done():
            print(f"[RealtimeClient] Cancelling current action due to {reason}")
            self._current_action_task.cancel()
            try:
                await self._current_action_task
            except asyncio.CancelledError:
                pass
            finally:
                self._current_action_task = None

        if self.action_manager.isTakingAction or self.action_manager.isTalkingMovement:
            await self.action_manager.interrupt_actions(reset_posture=False)

    async def _drain_action_queue(self, *, reason: str) -> int:
        """Drain all queued actions."""
        drained = 0
        while not self._queued_actions.empty():
            try:
                self._queued_actions.get_nowait()
                self._queued_actions.task_done()
                drained += 1
            except asyncio.QueueEmpty:
                break
        if drained:
            print(f"[RealtimeClient] Cleared {drained} queued actions due to {reason}")
        return drained

    async def _clear_interaction_pipeline(self, *, reason: str, reset_pose: bool) -> None:
        """Clear all pending actions and audio."""
        print(f"[RealtimeClient] Clearing interaction pipeline ({reason})")
        await self._cancel_current_action(reason=reason)
        await self._drain_action_queue(reason=reason)

        try:
            self.audio_manager.interrupt_playback(reason)
        except Exception as exc:
            print(f"[RealtimeClient] Error clearing playback: {exc}")

        self.isReceivingAudio = False
        self._audio_idle_event.set()

        if reset_pose:
            try:
                await self.action_manager.interrupt_actions(reset_posture=True)
            except Exception as exc:
                print(f"[RealtimeClient] Error resetting posture: {exc}")

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _touch_activity(self) -> None:
        """Update all activity timestamps to current time."""
        now = time.time()
        self.last_model_audio_time = now
        self.last_user_speech_time = now
        self.last_response_created_time = now

    def _set_first_response(self) -> None:
        """Set the first response event if not already set."""
        if not self.first_response_event.is_set():
            self.first_response_event.set()

    def is_quiet_for(self, duration: float) -> bool:
        """Check if there's been no activity for the specified duration."""
        last_activity = max(
            self.last_model_audio_time,
            self.last_user_speech_time,
            self.last_response_created_time,
        )
        if self.isReceivingAudio:
            return False
        return (time.time() - last_activity) >= duration
