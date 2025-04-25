

from typing import Dict, List, Optional, Any, Union
import json

from app.llm_manager import LLMManager
from app.config import config
from app.logger import logger
from app.logging_system import get_logging_system, LogCategory, LogLevel

class BaseAgent:
    """
    Base class for all OpenManus agents with enhanced logging.
    
    This class provides common functionality for all agents, including
    LLM management and comprehensive logging of agent activities.
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize the base agent.
        
        Args:
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments
        """
        # Initialize LLM manager
        self.llm_manager = LLMManager()
        self.llm_manager.initialize_from_config()
        
        # Get logging system
        self.logging_system = get_logging_system()
        
        # Initialize agent state
        self.memory = []
        self.step_counter = 0
        
        # Log initialization
        self.logging_system.log(
            message=f"Agent initialized: {self.__class__.__name__}",
            category=LogCategory.AGENT,
            level=LogLevel.INFO
        )
        
    async def think(self) -> bool:
        """
        Process current state and decide next actions.
        
        This method should be implemented by subclasses to define
        the agent's thinking process.
        
        Returns:
            Boolean indicating whether thinking was successful
        """
        raise NotImplementedError("Subclasses must implement think()")
    
    async def run(self, prompt: str) -> Any:
        """
        Run the agent with the given prompt.
        
        This method should be implemented by subclasses to define
        the agent's execution flow.
        
        Args:
            prompt: The user prompt to process
            
        Returns:
            The result of running the agent
        """
        # Log user input
        self.logging_system.log_user_input(prompt)
        
        # Increment step counter
        self.step_counter = self.logging_system.next_step()
        
        # Log agent action
        await self.log_agent_action(f"Starting agent run with prompt: {prompt[:50]}...")
        
        raise NotImplementedError("Subclasses must implement run()")
    
    async def log_agent_action(self, action: str, details: Optional[Dict[str, Any]] = None):
        """
        Log agent action with structured information.
        
        Args:
            action: Description of the action
            details: Additional details about the action
        """
        self.logging_system.log_agent_action(
            action=action,
            details=details,
            step=self.step_counter
        )
    
    async def log_llm_interaction(self, prompt: str, response: str, model: str, config_name: str = "default"):
        """
        Log LLM interaction.
        
        Args:
            prompt: The prompt sent to the LLM
            response: The response from the LLM
            model: The model used for the interaction
            config_name: The configuration name used
        """
        self.logging_system.log_llm_interaction(
            prompt=prompt,
            response=response,
            model=model,
            config_name=config_name,
            step=self.step_counter
        )
    
    async def log_tool_usage(self, tool_name: str, inputs: Dict[str, Any], outputs: Any):
        """
        Log tool usage.
        
        Args:
            tool_name: Name of the tool used
            inputs: Inputs provided to the tool
            outputs: Outputs from the tool
        """
        self.logging_system.log_tool_usage(
            tool_name=tool_name,
            inputs=inputs,
            outputs=outputs,
            step=self.step_counter
        )
    
    async def next_step(self):
        """
        Increment the step counter and log the step transition.
        
        Returns:
            The new step counter value
        """
        self.step_counter = self.logging_system.next_step()
        await self.log_agent_action(f"Moving to step {self.step_counter}")
        return self.step_counter
    
    async def cleanup(self):
        """
        Clean up agent resources.
        
        This method should be called when shutting down the agent
        to ensure proper resource cleanup.
        """
        # Log cleanup
        await self.log_agent_action("Cleaning up agent resources")
        
        # Clean up LLM manager
        self.llm_manager.cleanup()
        
        # Log completion
        self.logging_system.log(
            message=f"Agent cleanup completed: {self.__class__.__name__}",
            category=LogCategory.AGENT,
            level=LogLevel.INFO
        )
