

import math
from typing import Dict, List, Optional, Union, AsyncGenerator

import tiktoken
from openai import (
    APIError,
    AsyncAzureOpenAI,
    AsyncOpenAI,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.bedrock import BedrockClient
from app.config import LLMSettings, config
from app.exceptions import TokenLimitExceeded
from app.logger import logger
from app.schema import (
    ROLE_VALUES,
    TOOL_CHOICE_TYPE,
    TOOL_CHOICE_VALUES,
    Message,
    ToolChoice,
)

# Constants for model capabilities
REASONING_MODELS = ["o1", "o3-mini"]
MULTIMODAL_MODELS = [
    "gpt-4-vision-preview",
    "gpt-4o",
    "gpt-4o-mini",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
]


class TokenCounter:
    """
    Utility class for counting tokens in text and images.
    
    This class provides methods to calculate token usage for various content types,
    which is essential for managing token limits with LLM APIs.
    """
    
    # Token constants
    BASE_MESSAGE_TOKENS = 4
    FORMAT_TOKENS = 2
    LOW_DETAIL_IMAGE_TOKENS = 85
    HIGH_DETAIL_TILE_TOKENS = 170
    
    # Image processing constants
    MAX_SIZE = 2048
    HIGH_DETAIL_TARGET_SHORT_SIDE = 768
    TILE_SIZE = 512

    def __init__(self, tokenizer):
        """
        Initialize the token counter with a tokenizer.
        
        Args:
            tokenizer: The tokenizer to use for counting tokens in text
        """
        self.tokenizer = tokenizer

    def count_text(self, text: str) -> int:
        """
        Calculate tokens for a text string.
        
        Args:
            text: The text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        return 0 if not text else len(self.tokenizer.encode(text))

    def count_image(self, image_item: dict) -> int:
        """
        Calculate tokens for an image based on detail level and dimensions.
        
        For "low" detail: fixed 85 tokens
        For "high" detail:
        1. Scale to fit in 2048x2048 square
        2. Scale shortest side to 768px
        3. Count 512px tiles (170 tokens each)
        4. Add 85 tokens
        
        Args:
            image_item: Dictionary containing image information
            
        Returns:
            Number of tokens for the image
        """
        detail = image_item.get("detail", "medium")
        
        # For low detail, always return fixed token count
        if detail == "low":
            return self.LOW_DETAIL_IMAGE_TOKENS
            
        # For medium detail (default in OpenAI), use high detail calculation
        # OpenAI doesn't specify a separate calculation for medium
        # For high detail, calculate based on dimensions if available
        if detail == "high" or detail == "medium":
            # If dimensions are provided in the image_item
            if "dimensions" in image_item:
                width, height = image_item["dimensions"]
                return self._calculate_high_detail_tokens(width, height)
                
            # Default values when dimensions aren't available or detail level is unknown
            if detail == "high":
                # Default to a 1024x1024 image calculation for high detail
                return self._calculate_high_detail_tokens(1024, 1024)  # 765 tokens
            elif detail == "medium":
                # Default to a medium-sized image for medium detail
                return 1024  # This matches the original default
            else:
                # For unknown detail levels, use medium as default
                return 1024

    def _calculate_high_detail_tokens(self, width: int, height: int) -> int:
        """
        Calculate tokens for high detail images based on dimensions.
        
        Args:
            width: Image width in pixels
            height: Image height in pixels
            
        Returns:
            Number of tokens for the image
        """
        # Step 1: Scale to fit in MAX_SIZE x MAX_SIZE square
        if width > self.MAX_SIZE or height > self.MAX_SIZE:
            scale = self.MAX_SIZE / max(width, height)
            width = int(width * scale)
            height = int(height * scale)
            
        # Step 2: Scale so shortest side is HIGH_DETAIL_TARGET_SHORT_SIDE
        scale = self.HIGH_DETAIL_TARGET_SHORT_SIDE / min(width, height)
        scaled_width = int(width * scale)
        scaled_height = int(height * scale)
        
        # Step 3: Count number of 512px tiles
        tiles_x = math.ceil(scaled_width / self.TILE_SIZE)
        tiles_y = math.ceil(scaled_height / self.TILE_SIZE)
        total_tiles = tiles_x * tiles_y
        
        # Step 4: Calculate final token count
        return (total_tiles * self.HIGH_DETAIL_TILE_TOKENS) + self.LOW_DETAIL_IMAGE_TOKENS

    def count_content(self, content: Union[str, List[Union[str, dict]]]) -> int:
        """
        Calculate tokens for message content.
        
        Args:
            content: Message content (text or list of content items)
            
        Returns:
            Number of tokens in the content
        """
        if not content:
            return 0
            
        if isinstance(content, str):
            return self.count_text(content)
            
        token_count = 0
        for item in content:
            if isinstance(item, str):
                token_count += self.count_text(item)
            elif isinstance(item, dict):
                if "text" in item:
                    token_count += self.count_text(item["text"])
                elif "image_url" in item:
                    token_count += self.count_image(item)
                    
        return token_count

    def count_tool_calls(self, tool_calls: List[dict]) -> int:
        """
        Calculate tokens for tool calls.
        
        Args:
            tool_calls: List of tool call dictionaries
            
        Returns:
            Number of tokens in the tool calls
        """
        token_count = 0
        for tool_call in tool_calls:
            if "function" in tool_call:
                function = tool_call["function"]
                token_count += self.count_text(function.get("name", ""))
                token_count += self.count_text(function.get("arguments", ""))
        return token_count

    def count_message_tokens(self, messages: List[dict]) -> int:
        """
        Calculate the total number of tokens in a message list.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Total number of tokens in the messages
        """
        total_tokens = self.FORMAT_TOKENS  # Base format tokens
        
        for message in messages:
            tokens = self.BASE_MESSAGE_TOKENS  # Base tokens per message
            
            # Add role tokens
            tokens += self.count_text(message.get("role", ""))
            
            # Add content tokens
            if "content" in message:
                tokens += self.count_content(message["content"])
                
            # Add tool calls tokens
            if "tool_calls" in message:
                tokens += self.count_tool_calls(message["tool_calls"])
                
            # Add name and tool_call_id tokens
            tokens += self.count_text(message.get("name", ""))
            tokens += self.count_text(message.get("tool_call_id", ""))
            
            total_tokens += tokens
            
        return total_tokens


class LLM:
    """
    LLM client implementation for OpenManus.
    
    This class has been refactored to remove the singleton pattern,
    allowing multiple LLM instances to be used simultaneously.
    """

    def __init__(self, config_name: str = "default", llm_config: Optional[LLMSettings] = None):
        """
        Initialize an LLM instance with the specified configuration.
        
        Args:
            config_name: Name of the configuration to use
            llm_config: Optional LLMSettings object to use instead of loading from config
        """
        # Initialize LLM with configuration
        llm_config = llm_config or config.llm
        llm_config = llm_config.get(config_name, llm_config["default"])
        
        self.model = llm_config.model
        self.max_tokens = llm_config.max_tokens
        self.temperature = llm_config.temperature
        self.api_type = llm_config.api_type
        self.api_key = llm_config.api_key
        self.api_version = llm_config.api_version
        self.base_url = llm_config.base_url
        self.config_name = config_name
        
        # Add token counting related attributes
        self.total_input_tokens = 0
        self.total_completion_tokens = 0
        self.max_input_tokens = (
            llm_config.max_input_tokens if hasattr(llm_config, "max_input_tokens") else None
        )
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model)
        except KeyError:
            # If the model is not in tiktoken's presets, use cl100k_base as default
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
            
        # Initialize client based on API type
        if self.api_type == "azure":
            self.client = AsyncAzureOpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                api_version=self.api_version,
            )
        elif self.api_type == "aws":
            self.client = BedrockClient()
        else:
            self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            
        self.token_counter = TokenCounter(self.tokenizer)
        
        logger.info(f"Initialized LLM instance with model {self.model} (config: {config_name})")

    def count_tokens(self, text: str) -> int:
        """
        Calculate the number of tokens in a text.
        
        Args:
            text: The text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text))

    def count_message_tokens(self, messages: List[dict]) -> int:
        """
        Calculate the number of tokens in a message list.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Number of tokens in the messages
        """
        return self.token_counter.count_message_tokens(messages)

    def update_token_count(self, input_tokens: int, completion_tokens: int = 0) -> None:
        """
        Update token counts.
        
        Args:
            input_tokens: Number of input tokens
            completion_tokens: Number of completion tokens
        """
        # Only track tokens if max_input_tokens is set
        self.total_input_tokens += input_tokens
        self.total_completion_tokens += completion_tokens
        
        logger.info(
            f"Token usage: Input={input_tokens}, Completion={completion_tokens}, "
            f"Cumulative Input={self.total_input_tokens}, Cumulative Completion={self.total_completion_tokens}, "
            f"Total={input_tokens + completion_tokens}, Cumulative Total={self.total_input_tokens + self.total_completion_tokens}"
        )

    def check_token_limit(self, input_tokens: int) -> bool:
        """
        Check if token limits are exceeded.
        
        Args:
            input_tokens: Number of input tokens
            
        Returns:
            True if token limits are not exceeded, False otherwise
        """
        if self.max_input_tokens is not None:
            return (self.total_input_tokens + input_tokens) <= self.max_input_tokens
            
        # If max_input_tokens is not set, always return True
        return True

    def get_limit_error_message(self, input_tokens: int) -> str:
        """
        Get error message for token limit exceeded.
        
        Args:
            input_tokens: Number of input tokens
            
        Returns:
            Error message
        """
        return (
            f"Token limit exceeded: {self.total_input_tokens} + {input_tokens} > {self.max_input_tokens}. "
            f"Please reduce the size of your input or increase the token limit."
        )

    @retry(
        retry=retry_if_exception_type((APIError, RateLimitError)),
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(5),
    )
    async def get_chat_completion(
        self,
        messages: List[dict],
        stream: bool = False,
        tool_choice: Optional[Union[str, Dict]] = None,
        **kwargs,
    ) -> Union[ChatCompletion, AsyncGenerator[ChatCompletionMessage, None]]:
        """
        Get chat completion from LLM.
        
        Args:
            messages: List of message dictionaries
            stream: Whether to stream the response
            tool_choice: Tool choice configuration
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            Chat completion or async generator for streaming
            
        Raises:
            TokenLimitExceeded: If token limits are exceeded
        """
        # Count tokens in messages
        input_tokens = self.count_message_tokens(messages)
        
        # Check token limits
        if not self.check_token_limit(input_tokens):
            raise TokenLimitExceeded(self.get_limit_error_message(input_tokens))
            
        # Prepare request parameters
        request_params = {
            "messages": messages,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": stream,
            **kwargs,
        }
        
        # Add tool_choice if provided
        if tool_choice is not None:
            request_params["tool_choice"] = tool_choice
            
        try:
            # Make API request
            if self.api_type == "aws":
                # Special handling for AWS Bedrock
                response = await self.client.create_chat_completion(**request_params)
            else:
                # Standard handling for OpenAI and Azure
                response = await self.client.chat.completions.create(**request_params)
                
            # Update token counts for non-streaming responses
            if not stream:
                self.update_token_count(
                    input_tokens=input_tokens,
                    completion_tokens=response.usage.completion_tokens if hasattr(response, "usage") else 0,
                )
                
            return response
        except (APIError, RateLimitError) as e:
            logger.error(f"API error: {e}")
            raise
        except AuthenticationError as e:
            logger.error(f"Authentication error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise

    def get_model_capabilities(self) -> List[str]:
        """
        Get the capabilities of the current model.
        
        Returns:
            List of capability strings
        """
        capabilities = []
        
        # Check for vision capability
        if any(model_id in self.model for model_id in MULTIMODAL_MODELS):
            capabilities.append("vision")
            
        # Check for reasoning capability
        if any(model_id in self.model for model_id in REASONING_MODELS):
            capabilities.append("reasoning")
            
        return capabilities

    def __str__(self) -> str:
        """
        Get string representation of the LLM instance.
        
        Returns:
            String representation
        """
        return f"LLM(model={self.model}, config={self.config_name})"
