import os
import json

def setup_environment(config_path='config.json', cuda_visible_devices=None):
    """
    Setup environment variables from a config file.
    
    Args:
        config_path (str): Path to the configuration JSON file.
        cuda_visible_devices (str, optional): Value for CUDA_VISIBLE_DEVICES.
                                              If None, it won't be set here, 
                                              allowing it to be set externally or by default.
    
    Returns:
        dict: The loaded configuration dictionary.
    """
    # Check if config file exists
    if not os.path.exists(config_path):
        # Fallback to looking in the project root if not found in current dir
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        root_config_path = os.path.join(project_root, config_path)
        if os.path.exists(root_config_path):
            config_path = root_config_path
        else:
            # If not found, just return empty config instead of raising error to allow env vars
            print(f"Warning: Config file not found at {config_path}. Using environment variables.")
            return {}

    with open(config_path, 'r') as file:
        env_config = json.load(file)

    # Set HF_HOME
    if 'HF_HOME' in env_config:
        os.environ['HF_HOME'] = env_config['HF_HOME']
    
    # Set Hugging Face Token
    if 'access_token' in env_config:
        os.environ['HUGGINGFACE_HUB_TOKEN'] = env_config['access_token']
    
    # Set Together API Key
    if 'TOGETHER_API_KEY' in env_config:
        os.environ['TOGETHER_API_KEY'] = env_config['TOGETHER_API_KEY']
    
    # Set CUDA_VISIBLE_DEVICES if provided, otherwise respect existing env var or config
    if cuda_visible_devices is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_visible_devices)
    elif 'CUDA_VISIBLE_DEVICES' in env_config and 'CUDA_VISIBLE_DEVICES' not in os.environ:
         # Only set from config if not already set in environment (precedence: Env Var > Func Arg > Config File)
        os.environ['CUDA_VISIBLE_DEVICES'] = env_config['CUDA_VISIBLE_DEVICES']

    return env_config

