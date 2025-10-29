# Migration to Gemini Live API

This document outlines the changes made to switch from OpenAI's Realtime API to Google's Gemini Live API.

## Summary

Successfully migrated k9-polyvox from OpenAI's GPT Realtime API to Google's Gemini Live API. The system now uses the **gemini-2.0-flash-live-001** model, which is available in Google's free tier.

## Free Tier Benefits

**Gemini 2.0 Flash Live** free tier includes:
- 500 requests per day
- 250,000 tokens per minute
- Free Google Search grounding (while in Preview)
- Low-latency real-time audio interactions

## Key Changes

### 1. Dependencies (`requirements.txt`)
- **Removed**: `openai==1.109.1`, `openai-agents==0.3.2`
- **Added**: `google-genai`

### 2. API Configuration (`keys.py`)
- **Changed**: `OPENAI_API_KEY` → `GOOGLE_API_KEY`
- **Note**: Get your API key from https://aistudio.google.com/apikey

### 3. Model Configuration (`main.py`)
- **Model**: `models/gemini-2.0-flash-live-001`
- **Removed**: WebSocket URL and header-based authentication
- **Changed**: Client initialization now uses `api_key` parameter directly

### 4. Audio Configuration (`audio_manager.py`)
- **Input**: 16kHz PCM16 (required by Gemini)
- **Output**: 24kHz (from Gemini)
- **Changed**: Default model rate from 24kHz to 16kHz to match Gemini's input requirements

### 5. Voice Mapping (`system_prompts.py`)

OpenAI voices have been mapped to Gemini prebuilt voices:

| OpenAI Voice | Gemini Voice |
|--------------|--------------|
| ash          | Aoede        |
| ballad       | Puck         |
| echo         | Kore         |
| alloy        | Charon       |
| sage         | Leda         |
| shimmer      | Orus         |
| verse        | Zephyr       |
| coral        | Fenrir       |

Available Gemini voices: **Puck** (default), Charon, Kore, Fenrir, Aoede, Leda, Orus, Zephyr

### 6. Realtime Client (`realtime_client.py`)

Complete rewrite to use Gemini Live API:

#### Connection
- Uses `genai.Client` with async session management
- Connection via `client.aio.live.connect(model, config)`
- Configuration includes: `response_modalities`, `system_instruction`, `speech_config`, `tools`

#### Audio Streaming
- Input: Send via `session.send_realtime_input(audio=Blob(...))`
- Output: Receive via `async for response in session.receive()`
- Audio format: `audio/pcm;rate=16000` for input

#### Event Handling
- **Audio events**: `response.data` for incoming audio
- **Turn completion**: `response.server_content.turn_complete`
- **Tool calls**: `response.server_content.model_turn.parts[].function_call`
- **Text responses**: `response.text`

#### Tool/Function Calling
- Tools defined as Gemini `FunctionDeclaration` objects
- Tool responses sent via `session.send_tool_response(tool_call_id, response)`
- Function calls handled through existing `function_call_manager`

### 7. Tool Builder (`tool_builder.py`)
- **Removed**: OpenAI `FunctionTool` dependency
- **Changed**: Now returns tool specifications as dictionaries
- Tool specs are converted to Gemini format in `realtime_client.py`

## Architecture Comparison

### OpenAI Realtime API
```python
# Connection
session = await runner.run(model_config)
await session.__aenter__()

# Audio
await session.send_audio(audio_bytes)

# Events via SDK event types
async for event in session:
    if event.type == "audio":
        ...
```

### Gemini Live API
```python
# Connection
session = await client.aio.live.connect(model, config).__aenter__()

# Audio
await session.send_realtime_input(audio=Blob(...))

# Events via response attributes
async for response in session.receive():
    if response.data:
        ...
```

## Implementation Details

### Voice Activity Detection (VAD)
Gemini Live API has built-in VAD that automatically detects when users start/stop speaking. The API responds based on natural conversation flow.

### Session Configuration
```python
config = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    system_instruction="...",
    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                voice_name="Puck"
            )
        )
    ),
    tools=[...]  # Function declarations
)
```

### Turn Management
- Gemini manages conversation turns automatically
- `turn_complete` indicates when the model finishes responding
- Allows for natural interruptions and barge-in

## Testing Recommendations

1. **API Key Setup**
   - Set `GOOGLE_API_KEY` in `keys.py`
   - Obtain from: https://aistudio.google.com/apikey

2. **Audio Testing**
   - Verify 16kHz input audio quality
   - Test voice recognition and responses
   - Validate 24kHz output playback

3. **Function Calling**
   - Test all robot actions via `perform_action`
   - Verify tool calls are received and responses sent correctly
   - Check fallback handling for direct action calls

4. **Voice Testing**
   - Test different personas with mapped voices
   - Verify voice consistency throughout conversations

5. **Error Handling**
   - Test connection failures and reconnection
   - Verify graceful handling of tool errors
   - Check queue management during interruptions

## Known Limitations

1. **Voice Selection**: Limited to 8 prebuilt voices (vs OpenAI's voice customization)
2. **Model Options**: Currently using flash model; native audio models offer more features
3. **API Maturity**: Gemini Live API is still in preview/development

## Future Enhancements

1. **Native Audio Model**: Migrate to `gemini-2.5-flash-native-audio-preview-09-2025` for:
   - Affective (emotion-aware) dialogue
   - Proactive audio capabilities
   - Better multilingual performance

2. **Enhanced Voice**: Explore custom voice configuration options as they become available

3. **Streaming Optimization**: Fine-tune audio chunk sizes and buffering for latency

## Resources

- [Gemini Live API Docs](https://ai.google.dev/gemini-api/docs/live)
- [Gemini Pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Python GenAI SDK](https://github.com/googleapis/python-genai)
- [Live API Capabilities Guide](https://ai.google.dev/gemini-api/docs/live-guide)
