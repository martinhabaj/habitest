

import json
import logging
import os
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.config import config

class LogLevel(str, Enum):
    """Log levels for the enhanced logging system."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class LogCategory(str, Enum):
    """Categories for log entries to organize different types of logs."""
    SYSTEM = "SYSTEM"
    AGENT = "AGENT"
    LLM = "LLM"
    TOOL = "TOOL"
    USER = "USER"

class LogEntry:
    """
    Structured log entry for human-readable output.
    
    This class represents a single log entry with structured information,
    making it easy to generate both human-readable and machine-readable logs.
    """
    
    def __init__(
        self,
        message: str,
        category: LogCategory,
        level: LogLevel = LogLevel.INFO,
        step: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ):
        """
        Initialize a log entry.
        
        Args:
            message: The log message
            category: The category of the log entry
            level: The log level
            step: The step number (optional)
            details: Additional details (optional)
            timestamp: The timestamp (defaults to current time)
        """
        self.message = message
        self.category = category
        self.level = level
        self.step = step
        self.details = details or {}
        self.timestamp = timestamp or time.time()
        self.formatted_time = datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert log entry to dictionary.
        
        Returns:
            Dictionary representation of the log entry
        """
        return {
            "timestamp": self.formatted_time,
            "level": self.level,
            "category": self.category,
            "step": self.step,
            "message": self.message,
            "details": self.details,
        }
        
    def to_json(self) -> str:
        """
        Convert log entry to JSON string.
        
        Returns:
            JSON string representation of the log entry
        """
        return json.dumps(self.to_dict())
        
    def to_human_readable(self) -> str:
        """
        Convert log entry to human-readable string.
        
        Returns:
            Human-readable string representation of the log entry
        """
        step_str = f"[Step {self.step}] " if self.step is not None else ""
        details_str = f"\n  Details: {json.dumps(self.details, indent=2)}" if self.details else ""
        
        return f"[{self.formatted_time}] [{self.level}] [{self.category}] {step_str}{self.message}{details_str}"

class LoggingSystem:
    """
    Enhanced logging system for OpenManus.
    
    This class provides a comprehensive logging system that generates both
    human-readable and machine-readable logs, with structured information
    about agent actions, LLM interactions, and tool usage.
    """
    
    def __init__(self, log_dir: Optional[Path] = None, session_id: Optional[str] = None):
        """
        Initialize the logging system.
        
        Args:
            log_dir: Directory for log files (optional)
            session_id: Session identifier (optional)
        """
        self.log_dir = log_dir or Path(config.logs_root)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.step_counter = 0
        
        # Set up log files
        self.human_readable_log_path = self.log_dir / f"openmanus_{self.session_id}.log"
        self.json_log_path = self.log_dir / f"openmanus_{self.session_id}.json"
        
        # Initialize Python logger
        self.logger = logging.getLogger("openmanus")
        self.logger.setLevel(logging.DEBUG)
        
        # Remove existing handlers to avoid duplicates
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        # Add file handler for standard logging
        file_handler = logging.FileHandler(self.human_readable_log_path)
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(file_handler)
        
        # Add console handler for terminal output
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        self.logger.addHandler(console_handler)
        
        # Initialize log entries list for JSON output
        self.log_entries: List[LogEntry] = []
        
        # Log initialization
        self.log(
            "Logging system initialized",
            LogCategory.SYSTEM,
            LogLevel.INFO,
            details={"session_id": self.session_id}
        )
        
    def log(
        self,
        message: str,
        category: LogCategory,
        level: LogLevel = LogLevel.INFO,
        step: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log a message with structured information.
        
        Args:
            message: The log message
            category: The category of the log entry
            level: The log level
            step: The step number (optional)
            details: Additional details (optional)
        """
        log_entry = LogEntry(
            message=message,
            category=category,
            level=level,
            step=step if step is not None else self.step_counter,
            details=details,
        )
        
        # Add to log entries list
        self.log_entries.append(log_entry)
        
        # Log to human-readable log file
        self.logger.log(
            getattr(logging, level),
            log_entry.to_human_readable()
        )
        
        # Update JSON log file
        with open(self.json_log_path, "w") as f:
            json.dump([entry.to_dict() for entry in self.log_entries], f, indent=2)
            
    def next_step(self) -> int:
        """
        Increment step counter and return new value.
        
        Returns:
            The new step counter value
        """
        self.step_counter += 1
        return self.step_counter
        
    def get_log_file_paths(self) -> Dict[str, Path]:
        """
        Get paths to log files.
        
        Returns:
            Dictionary with paths to log files
        """
        return {
            "human_readable": self.human_readable_log_path,
            "json": self.json_log_path,
        }
    
    def log_llm_interaction(
        self,
        prompt: str,
        response: str,
        model: str,
        config_name: str,
        step: Optional[int] = None,
    ) -> None:
        """
        Log an LLM interaction.
        
        Args:
            prompt: The prompt sent to the LLM
            response: The response from the LLM
            model: The model used
            config_name: The configuration name
            step: The step number (optional)
        """
        # Check if we should include full prompts and responses
        include_prompts = config.logging_config and config.logging_config.include_llm_prompts
        include_responses = config.logging_config and config.logging_config.include_llm_responses
        
        details = {
            "model": model,
            "config_name": config_name,
        }
        
        if include_prompts:
            details["prompt"] = prompt
        else:
            details["prompt_preview"] = prompt[:100] + "..." if len(prompt) > 100 else prompt
            
        if include_responses:
            details["response"] = response
        else:
            details["response_preview"] = response[:100] + "..." if len(response) > 100 else response
        
        self.log(
            message=f"LLM interaction with model: {model} ({config_name})",
            category=LogCategory.LLM,
            level=LogLevel.INFO,
            step=step,
            details=details
        )
    
    def log_tool_usage(
        self,
        tool_name: str,
        inputs: Dict[str, Any],
        outputs: Any,
        step: Optional[int] = None,
    ) -> None:
        """
        Log a tool usage.
        
        Args:
            tool_name: The name of the tool
            inputs: The inputs to the tool
            outputs: The outputs from the tool
            step: The step number (optional)
        """
        # Convert outputs to string if not already
        if not isinstance(outputs, (str, dict, list)):
            outputs_str = str(outputs)
        else:
            outputs_str = outputs
            
        self.log(
            message=f"Tool usage: {tool_name}",
            category=LogCategory.TOOL,
            level=LogLevel.INFO,
            step=step,
            details={
                "tool_name": tool_name,
                "inputs": inputs,
                "outputs": outputs_str,
            }
        )
    
    def log_agent_action(
        self,
        action: str,
        details: Optional[Dict[str, Any]] = None,
        step: Optional[int] = None,
    ) -> None:
        """
        Log an agent action.
        
        Args:
            action: The action description
            details: Additional details (optional)
            step: The step number (optional)
        """
        self.log(
            message=action,
            category=LogCategory.AGENT,
            level=LogLevel.INFO,
            step=step,
            details=details
        )
    
    def log_user_input(
        self,
        prompt: str,
        step: Optional[int] = None,
    ) -> None:
        """
        Log user input.
        
        Args:
            prompt: The user prompt
            step: The step number (optional)
        """
        self.log(
            message="User prompt received",
            category=LogCategory.USER,
            level=LogLevel.INFO,
            step=step,
            details={"prompt": prompt}
        )

# Global logging system instance
logging_system = None

def initialize_logging_system(log_dir: Optional[Path] = None, session_id: Optional[str] = None) -> LoggingSystem:
    """
    Initialize the global logging system.
    
    Args:
        log_dir: Directory for log files (optional)
        session_id: Session identifier (optional)
        
    Returns:
        The initialized logging system
    """
    global logging_system
    logging_system = LoggingSystem(log_dir, session_id)
    return logging_system

def get_logging_system() -> LoggingSystem:
    """
    Get the global logging system instance.
    
    Returns:
        The global logging system instance
    """
    global logging_system
    if logging_system is None:
        logging_system = initialize_logging_system()
    return logging_system
