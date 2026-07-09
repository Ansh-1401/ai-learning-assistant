import os
import sys

# Ensure local package folder is prioritized in path for Windows environment
local_package_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "package"))
if os.path.exists(local_package_dir):
    sys.path.insert(0, local_package_dir)

import uvicorn
from app.core.config import settings

if __name__ == "__main__":
    print("Starting AI Learning Assistant Server...")
    print(f"Host: {settings.HOST}")
    print(f"Port: {settings.PORT}")
    print(f"Database: {settings.DATABASE_URL}")
    print(f"LLM Provider: {settings.LLM_PROVIDER}")
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True
    )
