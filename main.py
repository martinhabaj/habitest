
import asyncio
import os
from pathlib import Path

from app.agent.manus import Manus
from app.logger import logger
from app.logging_system import initialize_logging_system, LogCategory, LogLevel

async def main():
    """
    Main entry point for OpenManus.
    
    This function initializes the logging system, creates and runs the Manus agent,
    and ensures proper cleanup of resources.
    """
    # Initialize logging system
    log_dir = Path(os.environ.get("OPENMANUS_LOG_DIR", Path.home() / "openmanus_logs"))
    logging_system = initialize_logging_system(log_dir=log_dir)
    
    # Log application start
    logging_system.log(
        message="OpenManus application started",
        category=LogCategory.SYSTEM,
        level=LogLevel.INFO
    )
    
    # Create and initialize Manus agent
    agent = await Manus.create()
    
    try:
        prompt = input("Enter your prompt: ")
        if not prompt.strip():
            logger.warning("Empty prompt provided.")
            return
            
        logger.warning("Processing your request...")
        
        # Log user input
        logging_system.log(
            message="User prompt received",
            category=LogCategory.USER,
            level=LogLevel.INFO,
            details={"prompt": prompt}
        )
        
        # Run agent
        await agent.run(prompt)
        
        # Log completion
        logging_system.log(
            message="Request processing completed",
            category=LogCategory.SYSTEM,
            level=LogLevel.INFO
        )
        
        # Print log file locations
        log_files = logging_system.get_log_file_paths()
        print(f"\nExecution logs saved to:")
        print(f"  Human-readable log: {log_files['human_readable']}")
        print(f"  JSON log: {log_files['json']}")
        
    except KeyboardInterrupt:
        logging_system.log(
            message="Operation interrupted by user",
            category=LogCategory.SYSTEM,
            level=LogLevel.WARNING
        )
    finally:
        # Ensure agent resources are cleaned up before exiting
        await agent.cleanup()

if __name__ == "__main__":
    asyncio.run(main())
