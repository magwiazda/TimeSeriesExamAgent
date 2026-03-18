from pathlib import Path
import logging


class LoggerWrapper:
    """
    Generic logger that writes to a file and optionally to stdout.
    Caller is responsible for creating the log file path (e.g. run_dir, evaluation dir, etc.).
    """

    def __init__(self, log_file: Path):
        """
        Args:
            log_file: Full path to the log file. Parent directory will be created if needed.
        """
        log_dir = log_file.parent
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(f"LoggerWrapper-{id(self)}")
        self.logger.setLevel(logging.INFO)

        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()

        formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")

        fh = logging.FileHandler(str(log_file))
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

    def info(self, message):
        self.logger.info(message)

    def warning(self, message):
        self.logger.warning(message)

    def error(self, message):
        self.logger.error(message)

    def debug(self, message):
        self.logger.debug(message)

    def exception(self, message):
        self.logger.exception(message)
