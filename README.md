# AI Outbound Voice Agent

Production-ready AI-powered outbound calling system. **No Docker or Redis required** - uses Python-native scheduling.

## Technology Stack

| Component | Technology |
|-----------|------------|
| Telephony | **Twilio** (outbound calls, media streams) |
| STT | **Deepgram** (Nova-2 with VAD, noise reduction) |
| TTS | **Coqui TTS** (natural speech synthesis) |
| LLM | **OpenAI** (GPT-4 for conversation intelligence) |
| Knowledge Base | **Qdrant** (semantic search, context retrieval) |
| Database | **Supabase** (transcripts, summaries, metadata) |
| Scheduling | **APScheduler** (cron jobs, background tasks) |

## Features

- ✅ **Event-driven pipeline** with real-time audio streaming
- ✅ **Barge-in support** - caller can interrupt the AI
- ✅ **Voice Activity Detection (VAD)** - knows when caller is speaking
- ✅ **Answering Machine Detection (AMD)** - handles voicemail
- ✅ **Multi-turn context** - maintains conversation history
- ✅ **Knowledge retrieval** - semantic search from vector DB
- ✅ **Post-call processing** - transcripts, summaries, outcomes
- ✅ **Cron scheduling** - batch outbound calls
- ✅ **No Docker/Redis** - pure Python implementation

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configuration

```bash
cp .env.example .env
# Edit .env with your credentials
```

### 3. Start Qdrant (Vector Database)

Download from [Qdrant Releases](https://github.com/qdrant/qdrant/releases) or use [Qdrant Cloud](https://cloud.qdrant.io).

```bash
# Run locally
./qdrant
```

### 4. Database Setup (Supabase)

Run this SQL in Supabase SQL Editor:

```sql
CREATE TABLE calls (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT UNIQUE,
    phone_number TEXT NOT NULL,
    prompt_intro TEXT,
    system_prompt TEXT,
    status TEXT DEFAULT 'queued',
    outcome TEXT,
    summary TEXT,
    answered_by TEXT,
    duration_seconds INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    ended_at TIMESTAMPTZ,
    metadata JSONB DEFAULT '{}'::jsonb
);

CREATE TABLE transcripts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT REFERENCES calls(call_sid),
    transcript JSONB NOT NULL,
    turn_count INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE call_summaries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_sid TEXT REFERENCES calls(call_sid),
    summary TEXT,
    outcome TEXT,
    intents TEXT[],
    duration_seconds FLOAT,
    turn_count INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 5. Run the Server

```bash
# Development mode (with hot reload)
python run.py dev

# Or production mode
python run.py server --host 0.0.0.0 --port 8000

# Check environment setup
python run.py check
```

### 6. Expose to Internet (for Twilio webhooks)

```bash
ngrok http 8000
# Update SERVER_URL in .env with ngrok URL
```

## API Endpoints

### Initiate Outbound Call
```bash
POST /dial
{
    "phone_number": "+1234567890",
    "prompt_intro": "Sales call for Product X",
    "system_prompt": "You are a sales agent...",
    "greeting": "Hello! I'm calling about..."
}
```

### Schedule Batch Calls
```bash
POST /schedule
{
    "phone_numbers": ["+1234567890", "+0987654321"],
    "prompt_intro": "Batch campaign",
    "cron_expression": "0 9 * * 1-5"
}
```

### List Scheduled Jobs
```bash
GET /schedule/jobs
```

### Cancel Scheduled Job
```bash
DELETE /schedule/{job_id}
```

### Get Task Status
```bash
GET /tasks/{task_id}
```

### Knowledge Base
```bash
# Add document
POST /knowledge/add
{
    "content": "Product features...",
    "metadata": {"category": "products"}
}

# Search
GET /knowledge/search?query=pricing&limit=3
```

### Call Management
```bash
GET /calls/{call_sid}
POST /calls/{call_sid}/end
```

### Health Check
```bash
GET /health
```

## Project Structure

```
app/
├── main.py          # FastAPI app, webhooks, WebSocket handler
├── bot.py           # Voice pipeline (STT → LLM → TTS loop)
├── config.py        # Centralized configuration
├── scheduler.py     # APScheduler + async task queue
├── stt.py           # Deepgram STT with VAD
├── tts.py           # Coqui TTS with interruption
├── llm.py           # OpenAI conversation intelligence
├── knowledge.py     # Qdrant knowledge base
├── call_handler.py  # Twilio call state management
├── conversation.py  # Multi-turn context manager
└── db.py            # Supabase storage
```

## Conversation Flow

1. **API call** triggers outbound call via `/dial`
2. **Twilio dials** number, handles AMD
3. **If human answers**: Start voice pipeline
4. **Greeting** played via Coqui TTS
5. **Listen** for caller (Deepgram STT with VAD)
6. **Process** utterance (OpenAI intent detection)
7. **Fetch context** from Qdrant if needed
8. **Generate response** (OpenAI)
9. **Speak response** (Coqui TTS)
10. **If barge-in**: Stop TTS, return to listening
11. **If end signal**: Close call gracefully
12. **Store** transcript, summary, outcome in Supabase

## Environment Variables

| Variable | Description |
|----------|-------------|
| `TWILIO_ACCOUNT_SID` | Twilio account SID |
| `TWILIO_AUTH_TOKEN` | Twilio auth token |
| `TWILIO_FROM_NUMBER` | Twilio phone number |
| `DEEPGRAM_API_KEY` | Deepgram API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `COQUI_MODEL` | Coqui TTS model name |
| `QDRANT_HOST` | Qdrant server host |
| `QDRANT_PORT` | Qdrant server port |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_KEY` | Supabase anon key |
| `SERVER_URL` | Public server URL (for webhooks) |
| `MAX_WORKERS` | Background task workers (default: 4) |

## License

MIT
