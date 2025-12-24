#!/bin/bash

# ===========================================
# AI Outbound Voice Agent - Startup Script
# ===========================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=========================================${NC}"
echo -e "${GREEN}  AI Outbound Voice Agent              ${NC}"
echo -e "${GREEN}=========================================${NC}"

# Check if .env exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}Warning: .env file not found. Copying from .env.example${NC}"
    cp .env.example .env
    echo -e "${RED}Please edit .env with your credentials before running again.${NC}"
    exit 1
fi

# Parse command line arguments
MODE=${1:-"all"}

case $MODE in
    "docker")
        echo -e "${GREEN}Starting with Docker Compose...${NC}"
        docker-compose up -d
        echo -e "${GREEN}Services started. Logs: docker-compose logs -f${NC}"
        ;;
    
    "app")
        echo -e "${GREEN}Starting FastAPI application...${NC}"
        uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
        ;;
    
    "worker")
        echo -e "${GREEN}Starting Celery worker...${NC}"
        celery -A app.worker worker --loglevel=info --concurrency=4
        ;;
    
    "beat")
        echo -e "${GREEN}Starting Celery beat scheduler...${NC}"
        celery -A app.worker beat --loglevel=info
        ;;
    
    "redis")
        echo -e "${GREEN}Starting Redis...${NC}"
        docker run -d --name outbound-redis -p 6379:6379 redis:7-alpine
        ;;
    
    "qdrant")
        echo -e "${GREEN}Starting Qdrant...${NC}"
        docker run -d --name outbound-qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest
        ;;
    
    "dev")
        echo -e "${GREEN}Starting development environment...${NC}"
        
        # Start Redis and Qdrant in background
        echo -e "${YELLOW}Starting Redis...${NC}"
        docker run -d --name outbound-redis -p 6379:6379 redis:7-alpine 2>/dev/null || true
        
        echo -e "${YELLOW}Starting Qdrant...${NC}"
        docker run -d --name outbound-qdrant -p 6333:6333 qdrant/qdrant:latest 2>/dev/null || true
        
        # Wait for services
        sleep 3
        
        # Start Celery worker in background
        echo -e "${YELLOW}Starting Celery worker...${NC}"
        celery -A app.worker worker --loglevel=info --concurrency=2 &
        CELERY_PID=$!
        
        # Start FastAPI
        echo -e "${YELLOW}Starting FastAPI...${NC}"
        uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
        
        # Cleanup on exit
        kill $CELERY_PID 2>/dev/null || true
        ;;
    
    "all")
        echo -e "${GREEN}Starting all services with Docker Compose...${NC}"
        docker-compose up --build
        ;;
    
    "stop")
        echo -e "${YELLOW}Stopping all services...${NC}"
        docker-compose down
        docker stop outbound-redis outbound-qdrant 2>/dev/null || true
        docker rm outbound-redis outbound-qdrant 2>/dev/null || true
        echo -e "${GREEN}All services stopped.${NC}"
        ;;
    
    "logs")
        echo -e "${GREEN}Showing logs...${NC}"
        docker-compose logs -f
        ;;
    
    "test")
        echo -e "${GREEN}Running health check...${NC}"
        curl -s http://localhost:8000/health | python -m json.tool
        ;;
    
    *)
        echo -e "${YELLOW}Usage: ./run.sh [command]${NC}"
        echo ""
        echo "Commands:"
        echo "  docker  - Start with Docker Compose (daemon)"
        echo "  app     - Start FastAPI app only"
        echo "  worker  - Start Celery worker only"
        echo "  beat    - Start Celery beat scheduler only"
        echo "  redis   - Start Redis container only"
        echo "  qdrant  - Start Qdrant container only"
        echo "  dev     - Start local development environment"
        echo "  all     - Start all services (default)"
        echo "  stop    - Stop all services"
        echo "  logs    - Show Docker logs"
        echo "  test    - Run health check"
        ;;
esac
