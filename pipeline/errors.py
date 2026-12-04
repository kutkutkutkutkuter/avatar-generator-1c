class PipelineError(Exception):
    """Ошибка пайплайна с машинным кодом (для REST API и журнала 1С)."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)
