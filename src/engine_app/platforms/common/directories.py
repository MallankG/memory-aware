"""Standard folders for this user. Nothing is created here."""

import platformdirs

from engine_app.contracts.platform import AppPaths

APP_NAME = "memory-aware-engine"


def standard_paths(app_name: str = APP_NAME) -> AppPaths:
    dirs = platformdirs.PlatformDirs(app_name, appauthor=False)
    config, data = dirs.user_config_path, dirs.user_data_path
    if config == data:  # macOS and Windows use one folder for both.
        config, data, models = config / "config", data / "data", data / "models"
    else:
        models = data / "models"
    return AppPaths(config=config, data=data, models=models, logs=dirs.user_log_path)
