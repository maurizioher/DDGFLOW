"""
ENERGY PREDICTION PIPELINE — Abstract base class
Author: Maurizio Hernández Díaz  |  OOP refactor 2026
"""
from __future__ import annotations
import logging
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from .config import PipelineConfig
from .exceptions import StepInputError, StepExecutionError, ExternalToolError


class PipelineStep(ABC):
    """
    Abstract base for every pipeline step.
    Subclasses must implement:
        run()       → executes the step, returns True on success
        _validate() → raises StepInputError if required inputs are absent

    Optional overrides:
        summary()   → human-readable result summary
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._start_time: Optional[float] = None
        self._elapsed: Optional[float] = None
        self.result: Optional[Path] = None      # primary output of this step

    # ── Public interface ──────────────────────────────────────────────────

    def execute(self) -> bool:
        """Validate inputs, run the step, report timing."""
        self.logger.info("  Starting %s", self.__class__.__name__)
        self._validate()
        self._start_time = time.perf_counter()
        try:
            success = self.run()
        except (StepInputError, StepExecutionError, ExternalToolError):
            raise
        except Exception as exc:
            raise StepExecutionError(
                f"{self.__class__.__name__} failed unexpectedly: {exc}"
            ) from exc
        finally:
            self._elapsed = time.perf_counter() - (self._start_time or 0)
        if success:
            self.logger.info(" %s finished in %.1f s", self.__class__.__name__, self._elapsed)
        else:
            self.logger.error(" %s FAILED after %.1f s", self.__class__.__name__, self._elapsed)
        return success

    def summary(self) -> str:
        lines = [f"[{self.__class__.__name__}]"]
        if self.result:
            lines.append(f"  Output : {self.result}")
        if self._elapsed is not None:
            lines.append(f"  Time   : {self._elapsed:.1f} s")
        return "\n".join(lines)

    # ── Abstract interface ────────────────────────────────────────────────

    @abstractmethod
    def run(self) -> bool:
        """Execute the step logic.  Return True on success."""

    @abstractmethod
    def _validate(self) -> None:
        """Raise StepInputError if required inputs are missing."""

    # ── Helpers for subclasses ────────────────────────────────────────────

    def _require_file(self, path: Path, label: str = "") -> None:
        if not path.exists():
            label = label or str(path)
            raise StepInputError(f"Required file not found: {label}  →  {path}")

    def _require_param(self, value, name: str) -> None:
        if not value:
            raise StepInputError(f"Required parameter '{name}' is empty.")

    def _run_subprocess(
        self,
        cmd: list,
        cwd: Optional[Path] = None,
        env=None,
        label: str = "",
    ) -> subprocess.CompletedProcess:
        label = label or " ".join(str(c) for c in cmd[:3])
        self.logger.debug("  $ %s", " ".join(str(c) for c in cmd))
        result = subprocess.run(
            [str(c) for c in cmd],
            cwd=cwd,
            capture_output=True,
            text=True,
            env=env,
        )
        if result.stdout.strip():
            self.logger.debug("  stdout: %s", result.stdout.strip())
        if result.returncode != 0:
            self.logger.error("  stderr: %s", result.stderr.strip())
            raise ExternalToolError(
                f"{label} exited with code {result.returncode}:\n{result.stderr}"
            )
        return result

    def _ensure_dir(self, path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path


# ── Mixin for steps that delegate to an existing script ───────────────────

class ScriptStepMixin:
    """
    Mixin for steps that simply call one of the original pipeline scripts
    via the Python interpreter.
    """

    _script_path: Optional[Path] = None   # set by subclass

    def _call_script(self, extra_args: list, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        if self._script_path is None or not self._script_path.exists():
            raise StepInputError(f"Script not found: {self._script_path}")
        cmd = [sys.executable, str(self._script_path)] + [str(a) for a in extra_args]
        return self._run_subprocess(cmd, cwd=cwd, label=self._script_path.name)
