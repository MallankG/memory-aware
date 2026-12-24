class SettingsError(ValueError):
    """A setting is wrong. The text names the setting, never a secret or a full path."""
