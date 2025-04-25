

import json
import threading
import tomllib
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

def get_project_root() -> Path:
    """Get the project root directory"""
    return Path(__file__).resolve().parent.parent

PROJECT_ROOT = get_project_root()
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
LOGS_ROOT = PROJECT_ROOT / "logs"

class LLMSettings(BaseModel):
    """
    Configuration settings for an LLM instance.
    
    This class defines the configuration parameters for an LLM instance,
    including model, API endpoints, and generation parameters.
    """
    model: str = Field(..., description="Model name")
    base_url: str = Field(..., description="API base URL")
    api_key: str = Field(..., description="API key")
    max_tokens: int = Field(4096, description="Maximum number of tokens per request")
    max_input_tokens: Optional[int] = Field(
        None, description="Maximum input tokens to use across all requests (None for unlimited)",
    )
    temperature: float = Field(1.0, description="Sampling temperature")
    api_type: str = Field(..., description="Azure, Openai, AWS, or Ollama")
    api_version: str = Field(..., description="Azure Openai version if AzureOpenai")
    
    # Additional fields for model capabilities
    capabilities: List[str] = Field(
        default_factory=list, 
        description="List of model capabilities (e.g., vision, reasoning)"
    )

class ProxySettings(BaseModel):
    """Configuration settings for proxy servers."""
    server: str = Field(None, description="Proxy server address")
    username: Optional[str] = Field(None, description="Proxy username")
    password: Optional[str] = Field(None, description="Proxy password")

class SearchSettings(BaseModel):
    """Configuration settings for search functionality."""
    engine: str = Field(default="Google", description="Search engine the llm to use")
    fallback_engines: List[str] = Field(
        default_factory=lambda: ["DuckDuckGo", "Baidu", "Bing"],
        description="Fallback search engines to try if the primary engine fails",
    )
    retry_delay: int = Field(
        default=60, description="Seconds to wait before retrying all engines again after they all fail",
    )
    max_retries: int = Field(
        default=3, description="Maximum number of times to retry all engines when all fail",
    )
    lang: str = Field(
        default="en", description="Language code for search results (e.g., en, zh, fr)",
    )
    country: str = Field(
        default="us", description="Country code for search results (e.g., us, cn, uk)",
    )

class BrowserSettings(BaseModel):
    """Configuration settings for browser automation."""
    headless: bool = Field(False, description="Whether to run browser in headless mode")
    disable_security: bool = Field(
        True, description="Disable browser security features"
    )
    extra_chromium_args: List[str] = Field(
        default_factory=list, description="Extra arguments to pass to the browser"
    )
    chrome_instance_path: Optional[str] = Field(
        None, description="Path to a Chrome instance to use"
    )
    wss_url: Optional[str] = Field(
        None, description="Connect to a browser instance via WebSocket"
    )
    cdp_url: Optional[str] = Field(
        None, description="Connect to a browser instance via CDP"
    )
    proxy: Optional[ProxySettings] = Field(
        None, description="Proxy settings for the browser"
    )
    max_content_length: int = Field(
        2000, description="Maximum length for content retrieval operations"
    )

class SandboxSettings(BaseModel):
    """Configuration for the execution sandbox"""
    use_sandbox: bool = Field(False, description="Whether to use the sandbox")
    image: str = Field("python:3.12-slim", description="Base image")
    work_dir: str = Field("/workspace", description="Container working directory")
    memory_limit: str = Field("512m", description="Memory limit")
    cpu_limit: float = Field(1.0, description="CPU limit")
    timeout: int = Field(300, description="Default command timeout (seconds)")
    network_enabled: bool = Field(
        False, description="Whether network access is allowed"
    )

class MCPServerConfig(BaseModel):
    """Configuration for a single MCP server"""
    type: str = Field(..., description="Server connection type (sse or stdio)")
    url: Optional[str] = Field(None, description="Server URL for SSE connections")
    command: Optional[str] = Field(None, description="Command for stdio connections")
    args: List[str] = Field(
        default_factory=list, description="Arguments for stdio command"
    )

class MCPSettings(BaseModel):
    """Configuration for MCP (Model Context Protocol)"""
    server_reference: str = Field(
        "app.mcp.server", description="Module reference for the MCP server"
    )
    servers: Dict[str, MCPServerConfig] = Field(
        default_factory=dict, description="MCP server configurations"
    )

    @classmethod
    def load_server_config(cls) -> Dict[str, MCPServerConfig]:
        """Load MCP server configuration from JSON file"""
        config_path = PROJECT_ROOT / "config" / "mcp.json"
        try:
            config_file = config_path if config_path.exists() else None
            if not config_file:
                return {}
            with config_file.open() as f:
                data = json.load(f)
            servers = {}
            for server_id, server_config in data.get("mcpServers", {}).items():
                servers[server_id] = MCPServerConfig(
                    type=server_config["type"],
                    url=server_config.get("url"),
                    command=server_config.get("command"),
                    args=server_config.get("args", []),
                )
            return servers
        except Exception as e:
            raise ValueError(f"Failed to load MCP server config: {e}")

class LoggingSettings(BaseModel):
    """Configuration for the enhanced logging system"""
    enabled: bool = Field(True, description="Whether to enable enhanced logging")
    log_dir: Optional[str] = Field(None, description="Directory for log files")
    log_level: str = Field("INFO", description="Logging level")
    human_readable_format: bool = Field(True, description="Whether to generate human-readable logs")
    json_format: bool = Field(True, description="Whether to generate JSON logs")
    include_llm_prompts: bool = Field(False, description="Whether to include full LLM prompts in logs")
    include_llm_responses: bool = Field(False, description="Whether to include full LLM responses in logs")

class AppConfig(BaseModel):
    """Main application configuration"""
    llm: Dict[str, LLMSettings] = Field(..., description="LLM configurations")
    sandbox: Optional[SandboxSettings] = Field(
        None, description="Sandbox configuration"
    )
    browser_config: Optional[BrowserSettings] = Field(
        None, description="Browser configuration"
    )
    search_config: Optional[SearchSettings] = Field(
        None, description="Search configuration"
    )
    mcp_config: Optional[MCPSettings] = Field(None, description="MCP configuration")
    logging_config: Optional[LoggingSettings] = Field(None, description="Logging configuration")

    class Config:
        arbitrary_types_allowed = True

class Config:
    """
    Singleton configuration manager for OpenManus.
    
    This class manages the application configuration, loading it from TOML files
    and providing access to configuration settings throughout the application.
    """
    _instance = None
    _lock = threading.Lock()
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._initialized:
            with self._lock:
                if not self._initialized:
                    self._config = None
                    self._load_initial_config()
                    self._initialized = True

    @staticmethod
    def _get_config_path() -> Path:
        """
        Get the path to the configuration file.
        
        Returns:
            Path to the configuration file
            
        Raises:
            FileNotFoundError: If no configuration file is found
        """
        root = PROJECT_ROOT
        config_path = root / "config" / "config.toml"
        if config_path.exists():
            return config_path
        example_path = root / "config" / "config.example.toml"
        if example_path.exists():
            return example_path
        raise FileNotFoundError("No configuration file found in config directory")

    def _load_config(self) -> dict:
        """
        Load the configuration from the TOML file.
        
        Returns:
            Dictionary containing the configuration
        """
        config_path = self._get_config_path()
        with config_path.open("rb") as f:
            return tomllib.load(f)

    def _load_initial_config(self):
        """
        Load the initial configuration and create the AppConfig object.
        
        This method processes the raw configuration from the TOML file and
        creates structured configuration objects for different components.
        """
        raw_config = self._load_config()
        
        # Process LLM configurations
        base_llm = raw_config.get("llm", {})
        llm_configs = {}
        
        # Set up default LLM configuration
        default_settings = {
            "model": base_llm.get("model"),
            "base_url": base_llm.get("base_url"),
            "api_key": base_llm.get("api_key"),
            "max_tokens": base_llm.get("max_tokens", 4096),
            "max_input_tokens": base_llm.get("max_input_tokens"),
            "temperature": base_llm.get("temperature", 1.0),
            "api_type": base_llm.get("api_type", ""),
            "api_version": base_llm.get("api_version", ""),
            "capabilities": base_llm.get("capabilities", []),
        }
        
        # Create default LLM settings
        llm_configs["default"] = LLMSettings(**default_settings)
        
        # Process specialized LLM configurations
        for key, value in raw_config.get("llm", {}).items():
            if isinstance(value, dict):
                # Create specialized config by merging with default settings
                specialized_settings = default_settings.copy()
                specialized_settings.update(value)
                llm_configs[key] = LLMSettings(**specialized_settings)

        # Handle browser config
        browser_config = raw_config.get("browser", {})
        browser_settings = None
        if browser_config:
            # Handle proxy settings
            proxy_config = browser_config.get("proxy", {})
            proxy_settings = None
            if proxy_config and proxy_config.get("server"):
                proxy_settings = ProxySettings(
                    **{
                        k: v
                        for k, v in proxy_config.items()
                        if k in ["server", "username", "password"] and v
                    }
                )
            
            # Filter valid browser config parameters
            valid_browser_params = {
                k: v
                for k, v in browser_config.items()
                if k in BrowserSettings.__annotations__ and v is not None
            }
            
            # If there is proxy settings, add it to the parameters
            if proxy_settings:
                valid_browser_params["proxy"] = proxy_settings
                
            # Only create BrowserSettings when there are valid parameters
            if valid_browser_params:
                browser_settings = BrowserSettings(**valid_browser_params)

        # Handle search config
        search_config = raw_config.get("search", {})
        search_settings = None
        if search_config:
            search_settings = SearchSettings(**search_config)

        # Handle sandbox config
        sandbox_config = raw_config.get("sandbox", {})
        if sandbox_config:
            sandbox_settings = SandboxSettings(**sandbox_config)
        else:
            sandbox_settings = SandboxSettings()

        # Handle MCP config
        mcp_config = raw_config.get("mcp", {})
        mcp_settings = None
        if mcp_config:
            # Load server configurations from mcp.json
            servers = MCPSettings.load_server_config()
            mcp_settings = MCPSettings(
                server_reference=mcp_config.get("server_reference", "app.mcp.server"),
                servers=servers,
            )
            
        # Handle logging config
        logging_config = raw_config.get("logging", {})
        logging_settings = None
        if logging_config:
            logging_settings = LoggingSettings(**logging_config)
        else:
            # Default logging settings
            logging_settings = LoggingSettings()

        # Create the AppConfig object
        self._config = AppConfig(
            llm=llm_configs,
            sandbox=sandbox_settings,
            browser_config=browser_settings,
            search_config=search_settings,
            mcp_config=mcp_settings,
            logging_config=logging_settings,
        )

    @property
    def llm(self) -> Dict[str, LLMSettings]:
        """Get LLM configurations"""
        return self._config.llm

    @property
    def sandbox(self) -> Optional[SandboxSettings]:
        """Get sandbox configuration"""
        return self._config.sandbox

    @property
    def browser_config(self) -> Optional[BrowserSettings]:
        """Get browser configuration"""
        return self._config.browser_config

    @property
    def search_config(self) -> Optional[SearchSettings]:
        """Get search configuration"""
        return self._config.search_config

    @property
    def mcp_config(self) -> Optional[MCPSettings]:
        """Get MCP configuration"""
        return self._config.mcp_config
        
    @property
    def logging_config(self) -> Optional[LoggingSettings]:
        """Get logging configuration"""
        return self._config.logging_config

    @property
    def workspace_root(self) -> Path:
        """Get workspace root directory"""
        return WORKSPACE_ROOT
        
    @property
    def logs_root(self) -> Path:
        """Get logs root directory"""
        return LOGS_ROOT

# Global configuration instance
config = Config()
