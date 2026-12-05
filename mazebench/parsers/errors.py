class MazeError(ValueError):
    """Raised when a maze file cannot be parsed or fails validation.

    `errors` is the full list of problems found (all are reported, not just the first).
    """

    def __init__(self, errors: list[str], warnings: list[str] | None = None):
        self.errors = list(errors)
        self.warnings = list(warnings or [])
        msg = "Invalid maze:\n" + "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(msg)
