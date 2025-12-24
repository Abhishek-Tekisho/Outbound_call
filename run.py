"""
Startup script for AI Outbound Voice Agent.
No Docker or Redis required - pure Python.
"""
import os
import sys
import asyncio
import argparse

import uvicorn
from dotenv import load_dotenv

load_dotenv()


def check_env():
    """Check if required environment variables are set."""
    required = [
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN", 
        "TWILIO_FROM_NUMBER",
        "DEEPGRAM_API_KEY",
        "OPENAI_API_KEY",
        "SUPABASE_URL",
        "SUPABASE_KEY",
    ]
    
    missing = [var for var in required if not os.getenv(var)]
    
    if missing:
        print("❌ Missing required environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\nPlease copy .env.example to .env and fill in your credentials.")
        return False
    
    print("✅ All required environment variables are set")
    return True


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the FastAPI server."""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           AI OUTBOUND VOICE AGENT                            ║
║           Python-native scheduling (no Docker/Redis)         ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    if not check_env():
        sys.exit(1)
    
    print(f"\n🚀 Starting server at http://{host}:{port}")
    print(f"📖 API docs at http://{host}:{port}/docs")
    print(f"🔧 Health check at http://{host}:{port}/health\n")
    
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


def run_qdrant():
    """Start Qdrant vector database (standalone)."""
    import subprocess
    
    print("🔍 Starting Qdrant vector database...")
    print("   Download from: https://github.com/qdrant/qdrant/releases")
    print("   Or run: pip install qdrant-client[fastembed]")
    
    try:
        from qdrant_client import QdrantClient
        
        print("\n   Checking if Qdrant is running...")
        client = QdrantClient(host="localhost", port=6333, timeout=5)
        client.get_collections()
        print("   ✅ Qdrant is running at localhost:6333")
    except Exception as e:
        print(f"   ❌ Qdrant not accessible: {e}")
        print("\n   To run Qdrant locally:")
        print("   1. Download: https://github.com/qdrant/qdrant/releases")
        print("   2. Run: ./qdrant")
        print("   Or use Qdrant Cloud: https://cloud.qdrant.io")


def main():
    parser = argparse.ArgumentParser(
        description="AI Outbound Voice Agent - Startup Script"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Server command
    server_parser = subparsers.add_parser("server", help="Run the FastAPI server")
    server_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    server_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    server_parser.add_argument("--reload", action="store_true", help="Enable hot reload")
    
    # Dev command
    dev_parser = subparsers.add_parser("dev", help="Run in development mode")
    
    # Check command
    check_parser = subparsers.add_parser("check", help="Check environment setup")
    
    # Qdrant command
    qdrant_parser = subparsers.add_parser("qdrant", help="Check/start Qdrant")
    
    args = parser.parse_args()
    
    if args.command == "server":
        run_server(args.host, args.port, args.reload)
    
    elif args.command == "dev":
        run_server(reload=True)
    
    elif args.command == "check":
        check_env()
        run_qdrant()
    
    elif args.command == "qdrant":
        run_qdrant()
    
    else:
        # Default: run server in dev mode
        run_server(reload=True)


if __name__ == "__main__":
    main()
