

from typing import Dict, List, Optional, Union
from app.llm import LLM
from app.config import LLMSettings, config
from app.logger import logger

class LLMManager:
    """
    Manager for handling multiple LLM instances.
    
    This class provides centralized management of multiple LLM instances,
    allowing for dynamic model selection and parallel usage of different models.
    """
    
    def __init__(self):
        """Initialize the LLM Manager."""
        self.llm_instances: Dict[str, LLM] = {}
        self.default_llm_name: str = "default"
        
    def initialize_from_config(self):
        """
        Initialize LLM instances from configuration.
        
        This method loads all configured LLM instances from the configuration,
        making them available for use.
        """
        # Load default LLM
        self.get_llm(self.default_llm_name)
        
        # Load all other configured LLMs
        for config_name in config.llm:
            if config_name != "default" and config_name not in self.llm_instances:
                self.get_llm(config_name)
                
        logger.info(f"Initialized {len(self.llm_instances)} LLM instances: {', '.join(self.llm_instances.keys())}")
        
    def get_llm(self, config_name: str = "default") -> LLM:
        """
        Get or create an LLM instance for the specified configuration.
        
        Args:
            config_name: Name of the configuration to use
            
        Returns:
            LLM instance
            
        Raises:
            Exception: If LLM instance creation fails and no fallback is available
        """
        if config_name not in self.llm_instances:
            try:
                self.llm_instances[config_name] = LLM(config_name)
                logger.info(f"Created new LLM instance for configuration: {config_name}")
            except Exception as e:
                logger.error(f"Failed to create LLM instance for {config_name}: {e}")
                # Fall back to default if it exists and is different from the requested config
                if config_name != self.default_llm_name and self.default_llm_name in self.llm_instances:
                    logger.warning(f"Falling back to default LLM instance")
                    return self.llm_instances[self.default_llm_name]
                raise
                
        return self.llm_instances[config_name]
        
    def get_best_llm_for_task(self, task_description: str, required_capabilities: List[str] = None) -> LLM:
        """
        Select the most appropriate LLM for a given task based on capabilities.
        
        This method implements intelligent routing of requests to appropriate models
        based on task requirements and model capabilities.
        
        Args:
            task_description: Description of the task to be performed
            required_capabilities: List of capabilities required (e.g., ["vision", "reasoning"])
            
        Returns:
            The most appropriate LLM instance
        """
        if not required_capabilities:
            return self.get_llm(self.default_llm_name)
            
        # Simple capability-based routing
        if "vision" in required_capabilities and "vision" in config.llm:
            return self.get_llm("vision")
            
        # Check all available models for required capabilities
        for config_name, llm_instance in self.llm_instances.items():
            if all(capability in llm_instance.get_model_capabilities() for capability in required_capabilities):
                logger.info(f"Selected {config_name} LLM for task requiring {required_capabilities}")
                return llm_instance
        
        # If no perfect match, try to find a model with at least one required capability
        for capability in required_capabilities:
            for config_name, llm_instance in self.llm_instances.items():
                if capability in llm_instance.get_model_capabilities():
                    logger.info(f"Selected {config_name} LLM for task requiring {capability} (partial match)")
                    return llm_instance
        
        # Default fallback
        logger.warning(f"No suitable LLM found for capabilities {required_capabilities}, using default")
        return self.get_llm(self.default_llm_name)
    
    def get_all_llms(self) -> Dict[str, LLM]:
        """
        Get all available LLM instances.
        
        Returns:
            Dictionary of LLM instances
        """
        return self.llm_instances
    
    def cleanup(self):
        """
        Clean up resources for all LLM instances.
        
        This method should be called when shutting down the application
        to ensure proper resource cleanup.
        """
        logger.info(f"Cleaning up {len(self.llm_instances)} LLM instances")
        self.llm_instances.clear()
