import logging
from logging import Logger
from logging.handlers import RotatingFileHandler
from typing import Optional


def get_logger(name: Optional[str] = None,
			   log_file: Optional[str] = None,
			   level: int = logging.INFO,
			   max_bytes: int = 10 * 1024 * 1024,
			   backup_count: int = 5,
			   to_console: bool = True) -> Logger:
	"""Return a configured logger.

	- `name`: logger name (useful for module-specific loggers)
	- `log_file`: optional path to a rotating file handler
	- `level`: logging level
	- `to_console`: whether to attach a StreamHandler
	"""
	logger = logging.getLogger(name)
	logger.setLevel(level)

	# Avoid adding handlers multiple times in interactive runs
	if logger.handlers:
		return logger

	fmt = logging.Formatter(
		"%(asctime)s - %(name)s - %(levelname)s - %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)

	if to_console:
		ch = logging.StreamHandler()
		ch.setLevel(level)
		ch.setFormatter(fmt)
		logger.addHandler(ch)

	if log_file:
		fh = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count)
		fh.setLevel(level)
		fh.setFormatter(fmt)
		logger.addHandler(fh)

	return logger


__all__ = ["get_logger"]
