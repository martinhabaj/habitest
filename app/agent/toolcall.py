

import json
import asyncio
from typing import Dict, List, Optional, Any, Union

from app.agent.base import BaseAgent
from app.config import config
from app.logger import logger
from app.schema import Message, ToolChoice
from app.tool import ToolCollection

class ToolCallAgent(BaseAgent):
    """
    Agent that uses LLM to decide which tools to call.
    
    This class implements an agent that uses LLM to make decisions about
    which tools to call, with enhanced logging and multi-LLM support.
    """
    
    name: str = "ToolCallAgent"
    description: str = "Agent that uses LLM to decide which tools to call"
    system_prompt: str = "You are a helpful assistant."
    next_step_prompt: str = "What should I do next?"
    max_observe: int = 1000
    max_steps: int = 10
    available_tools: ToolCollection = None
    special_tool_names: list[str] = []
    
    def __init__(self, *args, **kwargs):
        """
        Initialize the ToolCallAgent.
        
        Args:
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments
        """
        super().__init__(*args, **kwargs)
        self.special_tool_names = []  # Fixed: Initialized in __init__
        
        self.available_tools = ToolCollection()
        # Initialize memory
        self.memory = []
        
        # Initialize available tools if not already set
        if self.available_tools is None:
            self.available_tools = ToolCollection()
            
        # Log initialization with available tools
        self.logging_system.log_agent_action(
            action=f"ToolCallAgent initialized with {len(self.available_tools.tools)} tools",
            details={"tools": [tool.name for tool in self.available_tools.tools]}
        )
    
    async def run(self, prompt: str) -> Any:
        """
        Run the agent with the given prompt.
        
        This method implements the agent's execution flow, using LLM to make
        decisions about which tools to call.
        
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
        
        # Initialize memory with system prompt and user prompt
        self.memory = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        # Main agent loop
        for step in range(self.max_steps):
            # Increment step counter
            self.step_counter = self.logging_system.next_step()
            
            # Log step start
            await self.log_agent_action(f"Starting step {step+1}/{self.max_steps}")
            
            # Think and decide next action
            success = await self.think()
            
            # Check if thinking was successful
            if not success:
                await self.log_agent_action(
                    action="Thinking failed, ending agent run",
                    details={"step": step+1, "max_steps": self.max_steps}
                )
                break
                
            # Check if we've reached a terminal state
            if self._check_terminal_state():
                await self.log_agent_action(
                    action="Reached terminal state, ending agent run",
                    details={"step": step+1, "max_steps": self.max_steps}
                )
                break
                
            # Log step completion
            await self.log_agent_action(f"Completed step {step+1}/{self.max_steps}")
            
        # Log run completion
        await self.log_agent_action("Agent run completed")
        
        # Return the final memory state
        return self.memory
    
    async def think(self) -> bool:
        """
        Process current state and decide next actions.
        
        This method implements the agent's thinking process, using LLM to
        generate the next action.
        
        Returns:
            Boolean indicating whether thinking was successful
        """
        # Log thinking start
        await self.log_agent_action("Thinking about next action")
        
        try:
            # Get completion from LLM
            completion = await self.get_completion(
                self.memory,
                tools=self.available_tools.to_openai_tools(),
                tool_choice="auto"
            )
            
            # Process completion
            message = completion.choices[0].message
            
            # Add message to memory
            self.memory.append(message.model_dump())
            
            # Log LLM response
            await self.log_llm_interaction(
                prompt=json.dumps(self.memory[-2]),
                response=json.dumps(message.model_dump()),
                model=completion.model,
                config_name="default"  # This could be enhanced to track which config was used
            )
            
            # Process tool calls if any
            if message.tool_calls:
                await self.process_tool_calls(message.tool_calls)
                
            return True
        except Exception as e:
            # Log error
            self.logging_system.log(
                message=f"Error during thinking: {str(e)}",
                category="AGENT",
                level="ERROR",
                step=self.step_counter,
                details={"error": str(e)}
            )
            return False
    
    async def get_completion(self, messages, **kwargs):
        """
        Get completion from LLM with appropriate model selection.
        
        This method selects the appropriate LLM model based on the task
        requirements and gets a completion from it.
        
        Args:
            messages: The messages to send to the LLM
            **kwargs: Additional arguments for the LLM
            
        Returns:
            The completion from the LLM
        """
        # Determine if this request requires specific capabilities
        required_capabilities = []
        
        # Check for vision capabilities needed
        for message in messages:
            if isinstance(message.get("content"), list):
                for content_item in message["content"]:
                    if isinstance(content_item, dict) and "image_url" in content_item:
                        required_capabilities.append("vision")
                        break
        
        # Get appropriate LLM for the task
        llm = self.llm_manager.get_best_llm_for_task(
            task_description=self.description,
            required_capabilities=required_capabilities
        )
        
        # Log model selection
        await self.log_agent_action(
            action=f"Selected LLM model: {llm.model}",
            details={"required_capabilities": required_capabilities}
        )
        
        # Get completion using the selected LLM
        return await llm.get_chat_completion(messages, **kwargs)
    
    async def process_tool_calls(self, tool_calls):
        """
        Process tool calls from LLM response.
        
        This method executes the tool calls and adds the results to memory.
        
        Args:
            tool_calls: The tool calls to process
        """
        for tool_call in tool_calls:
            # Log tool call
            await self.log_agent_action(
                action=f"Processing tool call: {tool_call.function.name}",
                details={"arguments": tool_call.function.arguments}
            )
            
            try:
                # Parse arguments
                arguments = json.loads(tool_call.function.arguments)
                
                # Execute tool
                result = await self.execute_tool_call(tool_call)
                
                # Log tool execution result
                await self.log_tool_usage(
                    tool_name=tool_call.function.name,
                    inputs=arguments,
                    outputs=result
                )
                
                # Add result to memory
                self.memory.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)[:self.max_observe],
                })
                
            except Exception as e:
                # Log error
                self.logging_system.log(
                    message=f"Error executing tool {tool_call.function.name}: {str(e)}",
                    category="TOOL",
                    level="ERROR",
                    step=self.step_counter,
                    details={
                        "tool_name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                        "error": str(e)
                    }
                )
                
                # Add error to memory
                self.memory.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": f"Error: {str(e)}",
                })
    
    async def execute_tool_call(self, tool_call):
        """
        Execute a tool call.
        
        Args:
            tool_call: The tool call to execute
            
        Returns:
            The result of the tool execution
        """
        tool_name = tool_call.function.name
        tool_args = json.loads(tool_call.function.arguments)
        
        # Log tool execution start
        await self.log_agent_action(
            action=f"Executing tool: {tool_name}",
            details={"arguments": tool_args}
        )
        
        # Execute tool
        result = await self.available_tools.execute(tool_name, **tool_args)
        
        return result
    
    def _check_terminal_state(self):
        """
        Check if the agent has reached a terminal state.
        
        Returns:
            Boolean indicating whether a terminal state has been reached
        """
        # Check if any special tools have been called
        for message in self.memory:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                for tool_call in message.get("tool_calls"):
                    if tool_call.get("function", {}).get("name") in getattr(self, "special_tool_names", []):
                        return True
        
        return False
