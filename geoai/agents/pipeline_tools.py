"""Sandboxed pipeline tools for geospatial AI agents.

Provides agent-callable tools for discovering registered GeoAI pipeline steps,
building and validating JSON/YAML pipeline configurations, and running pipelines
with strict workspace directory containment.
"""

from __future__ import annotations

import inspect
import json
import logging
import ntpath
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from strands import tool as _strands_tool
except ImportError:
    _strands_tool = None


def _tool(description: str) -> Any:
    """Apply ``strands.tool`` when compatible, degrading gracefully under stubs."""

    def _decorator(fn: Any) -> Any:
        if _strands_tool is None:
            return fn
        try:
            wrapped = _strands_tool(description=description)
            if callable(wrapped):
                return wrapped(fn)
        except TypeError:
            return fn
        return fn

    return _decorator


logger = logging.getLogger(__name__)

_PATH_LIKE_STEP_KEYS = frozenset(
    {
        "model_path",
        "input_path",
        "output_path",
        "input_dir",
        "output_dir",
        "checkpoint_dir",
        "checkpoint_path",
        "mask_file",
    }
)

_FILENAME_STEP_KEYS = frozenset({"output_filename"})
_FILENAME_FRAGMENT_STEP_KEYS = frozenset({"suffix", "output_format"})


class PipelineTools:
    """Sandboxed tools for building, validating, and running GeoAI pipelines.

    All file reads, config writes, and pipeline input/output/checkpoint paths
    are constrained to ``workspace_dir`` (and any optional ``allowed_roots``).
    Parent directory traversal (``..``) and symlink escapes are rejected.

    Args:
        workspace_dir: Root workspace directory for sandboxed file access.
            Defaults to the current working directory if omitted.
        allowed_roots: Optional additional allowed root directories.
    """

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        allowed_roots: Optional[List[str]] = None,
    ) -> None:
        base = workspace_dir if workspace_dir is not None else os.getcwd()
        self.workspace_dir: str = os.path.realpath(base)
        roots: List[str] = [self.workspace_dir]
        if allowed_roots is not None:
            roots.extend(os.path.realpath(r) for r in allowed_roots)
        self.allowed_roots: List[str] = roots

    def _resolve_and_validate_path(self, path: str) -> str:
        """Resolve ``path`` and enforce strict containment inside allowed roots.

        Args:
            path: Relative or absolute filesystem path.

        Returns:
            Resolved canonical path string.

        Raises:
            ValueError: If ``path`` is empty, contains NUL bytes or ``..``
                components, or resolves outside the allowed workspace roots.
        """
        if not path or not isinstance(path, str):
            raise ValueError("Path must be a non-empty string.")
        if "\x00" in path:
            raise ValueError("Access denied: path contains NUL byte.")
        if ".." in Path(path).parts:
            raise ValueError(
                f"Access denied: path '{path}' contains parent directory traversal ('..')."
            )

        candidate = (
            os.path.join(self.workspace_dir, path) if not os.path.isabs(path) else path
        )
        resolved = os.path.realpath(candidate)

        allowed = False
        for root in self.allowed_roots:
            try:
                if os.path.commonpath([root, resolved]) == root:
                    allowed = True
                    break
            except ValueError:
                continue

        if not allowed:
            raise ValueError(
                f"Access denied: path '{path}' resolves outside workspace '{self.workspace_dir}'."
            )
        return resolved

    def _resolve_and_validate_input(self, path: str) -> str:
        """Resolve an input path, also checking the sources of a VRT.

        Args:
            path: Relative or absolute path that a pipeline step may read.

        Returns:
            Resolved canonical path string.

        Raises:
            ValueError: If ``path``, or a file it refers to as a VRT, is not
                inside the allowed workspace roots.
        """
        from ..pipeline import _validate_virtual_sources

        resolved = self._resolve_and_validate_path(path)
        _validate_virtual_sources(resolved, self.allowed_roots)
        return resolved

    def _validate_simple_filename(self, filename: Any) -> str:
        """Ensure ``filename`` is a single safe filename without path components.

        Args:
            filename: Candidate filename from a step config.

        Returns:
            The unchanged filename.

        Raises:
            ValueError: If ``filename`` is not a non-empty simple name.
        """
        if (
            not isinstance(filename, str)
            or not filename.strip()
            or "\x00" in filename
            or "/" in filename
            or "\\" in filename
            or filename in (".", "..")
            or os.path.isabs(filename)
            or bool(ntpath.splitdrive(filename)[0])
            or Path(filename).name != filename
        ):
            raise ValueError(
                f"Access denied: filename {filename!r} must be a simple name "
                "without directory separators or traversal."
            )
        return filename

    def _validate_filename_fragment(self, fragment: Any) -> Any:
        """Reject path separators, drive prefixes, NUL bytes, or ``..`` in fragments.

        Args:
            fragment: Suffix or extension that a step joins into a filename.
                Non-string values are checked by their rendered text.

        Returns:
            The unchanged fragment, so ``Pipeline.validate()`` can report
            type errors itself.

        Raises:
            ValueError: If the rendered fragment could alter the output path.
        """
        if fragment is None:
            return fragment
        text = fragment if isinstance(fragment, str) else str(fragment)
        if (
            "\x00" in text
            or "/" in text
            or "\\" in text
            or ".." in text
            or os.path.isabs(text)
            or bool(ntpath.splitdrive(text)[0])
        ):
            raise ValueError(
                f"Access denied: filename fragment {fragment!r} must not contain "
                "path separators, drive prefixes, NUL bytes, or traversal ('..')."
            )
        return fragment

    def _parse_config_input(
        self, config_json_or_path: str
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Parse an inline JSON/YAML config string or read a sandboxed config file."""
        if not isinstance(config_json_or_path, str) or not config_json_or_path.strip():
            raise ValueError("Pipeline config must be a non-empty JSON string or path.")

        raw = config_json_or_path.strip()

        # Inline JSON object
        if raw.startswith("{"):
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Pipeline config JSON must represent an object.")
            return parsed, None

        # File path (must be inside workspace)
        resolved_path = self._resolve_and_validate_path(raw)
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(f"Pipeline config file not found: {raw}")

        ext = os.path.splitext(resolved_path)[1].lower()
        with open(resolved_path, "r", encoding="utf-8") as fh:
            if ext == ".json":
                parsed = json.load(fh)
            elif ext in (".yaml", ".yml"):
                try:
                    import yaml
                except ImportError as exc:
                    raise ImportError(
                        "PyYAML is required to load YAML pipeline configs."
                    ) from exc
                parsed = yaml.safe_load(fh)
            else:
                raise ValueError(
                    f"Unsupported config format '{ext}'. Use .json, .yaml, or .yml."
                )

        if not isinstance(parsed, dict):
            raise ValueError("Pipeline config file must contain a mapping object.")
        return parsed, resolved_path

    def _validate_config_dict(
        self, config: Dict[str, Any]
    ) -> Tuple[bool, List[str], List[Dict[str, Any]], List[str], Optional[Any]]:
        """Validate a parsed pipeline config dictionary without running setup/models."""
        from .. import pipeline as pipeline_mod

        registry = getattr(pipeline_mod, "_STEP_REGISTRY", {})
        errors: List[str] = []
        warnings: List[str] = []
        normalized_steps: List[Dict[str, Any]] = []
        resolved_step_dicts: List[Dict[str, Any]] = []
        pipe: Optional[Any] = None

        name = config.get("name", "pipeline")
        if (
            not isinstance(name, str)
            or not name.strip()
            or "/" in name
            or "\\" in name
            or name in (".", "..")
            or "\x00" in name
        ):
            errors.append(
                f"Invalid pipeline name {name!r}: must be a simple name without path separators."
            )

        max_workers = config.get("max_workers", 1)
        if (
            not isinstance(max_workers, int)
            or isinstance(max_workers, bool)
            or max_workers < 1
        ):
            errors.append(
                f"Invalid max_workers {max_workers!r}: must be a positive integer."
            )

        on_error = config.get("on_error", "skip")
        if on_error not in ("skip", "fail"):
            errors.append(f"Invalid on_error {on_error!r}: expected 'skip' or 'fail'.")

        executor_type = config.get("executor_type", "thread")
        if executor_type != "thread":
            errors.append(
                f"Unsupported executor_type {executor_type!r}: only 'thread' is supported."
            )

        checkpoint_dir = config.get("checkpoint_dir")
        resolved_ckpt: Optional[str] = None
        if checkpoint_dir is not None:
            try:
                resolved_ckpt = self._resolve_and_validate_path(str(checkpoint_dir))
            except ValueError as exc:
                errors.append(f"checkpoint_dir: {exc}")

        raw_steps = config.get("steps")
        if not isinstance(raw_steps, list) or len(raw_steps) == 0:
            errors.append("Pipeline config must define a non-empty 'steps' list.")
            return False, errors, normalized_steps, warnings, None

        for idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                errors.append(f"Step {idx} must be a dictionary.")
                continue
            step_copy = dict(step)
            step_type = step_copy.pop("type", None)
            if not step_type:
                errors.append(f"Step {idx} is missing required 'type' field.")
                continue
            if step_type not in registry:
                errors.append(
                    f"Step {idx} has unknown type '{step_type}'. "
                    f"Available: {sorted(registry.keys())}"
                )
                continue

            step_cls = registry[step_type]
            try:
                sig = inspect.signature(step_cls.__init__)
                sig.bind(None, **step_copy)
            except TypeError as exc:
                errors.append(f"Step {idx} ({step_type}) invalid parameters: {exc}")

            resolved_step: Dict[str, Any] = {"type": step_type, **step_copy}
            for key, val in step_copy.items():
                if key in _FILENAME_STEP_KEYS:
                    try:
                        resolved_step[key] = self._validate_simple_filename(val)
                    except ValueError as exc:
                        errors.append(
                            f"Step {idx} ({step_type}) parameter '{key}': {exc}"
                        )
                    continue
                if val is None:
                    continue
                if key in _PATH_LIKE_STEP_KEYS:
                    try:
                        resolved_step[key] = self._resolve_and_validate_input(str(val))
                    except ValueError as exc:
                        errors.append(
                            f"Step {idx} ({step_type}) parameter '{key}': {exc}"
                        )
                elif key == "aoi" and isinstance(val, (str, os.PathLike)):
                    try:
                        resolved_step[key] = self._resolve_and_validate_input(
                            os.fspath(val)
                        )
                    except ValueError as exc:
                        errors.append(
                            f"Step {idx} ({step_type}) parameter '{key}': {exc}"
                        )
                elif key in _FILENAME_FRAGMENT_STEP_KEYS:
                    try:
                        resolved_step[key] = self._validate_filename_fragment(val)
                    except ValueError as exc:
                        errors.append(
                            f"Step {idx} ({step_type}) parameter '{key}': {exc}"
                        )

            resolved_step_dicts.append(resolved_step)
            normalized_steps.append(
                {
                    "type": step_type,
                    "name": step_copy.get("name", step_type),
                    "params": step_copy,
                }
            )

        if not errors:
            try:
                pipe_kwargs = {k: v for k, v in config.items() if k != "steps"}
                if resolved_ckpt is not None:
                    pipe_kwargs["checkpoint_dir"] = resolved_ckpt
                pipe_kwargs["quiet"] = True
                pipe_steps = [
                    pipeline_mod._step_from_dict(d) for d in resolved_step_dicts
                ]
                for pipe_step in pipe_steps:
                    pipe_step._confine_outputs = True
                    pipe_step._allowed_input_roots = tuple(self.allowed_roots)
                candidate_pipe = pipeline_mod.Pipeline(steps=pipe_steps, **pipe_kwargs)
                validation = candidate_pipe.validate()
            except Exception as exc:
                errors.append(f"Pipeline validation failed: {exc}")
            else:
                errors.extend(validation["errors"])
                warnings.extend(validation["warnings"])
                if not errors:
                    pipe = candidate_pipe

        return len(errors) == 0, errors, normalized_steps, warnings, pipe

    @_tool(
        description="List all available GeoAI pipeline step types and their parameters"
    )
    def list_available_steps(self) -> str:
        """List registered GeoAI pipeline steps with parameter schemas.

        Returns:
            JSON string describing all registered pipeline steps.
        """
        from .. import pipeline as pipeline_mod

        registry = getattr(pipeline_mod, "_STEP_REGISTRY", {})
        steps: List[Dict[str, Any]] = []
        for step_type in sorted(registry.keys()):
            cls = registry[step_type]
            doc = inspect.getdoc(cls) or ""
            description = doc.splitlines()[0].strip() if doc else ""
            params: Dict[str, Any] = {}
            sig = inspect.signature(cls.__init__)
            for pname, param in sig.parameters.items():
                if pname == "self":
                    continue
                if param.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    continue
                p_info: Dict[str, Any] = {
                    "required": param.default is inspect.Parameter.empty
                }
                if param.default is not inspect.Parameter.empty:
                    p_info["default"] = param.default
                params[pname] = p_info
            steps.append(
                {
                    "type": step_type,
                    "description": description,
                    "parameters": params,
                }
            )
        return json.dumps({"count": len(steps), "steps": steps}, indent=2, default=str)

    @_tool(
        description="Validate a GeoAI pipeline JSON/YAML configuration string or workspace file path"
    )
    def validate_pipeline(self, config_json_or_path: str) -> str:
        """Validate step names, required parameters, and sandboxed paths in a pipeline config.

        Args:
            config_json_or_path: Inline JSON config string or path to a JSON/YAML
                config file inside ``workspace_dir``.

        Returns:
            JSON string with ``valid``, ``name``, ``steps``, ``errors``, and ``warnings``.
        """
        config, resolved_path = self._parse_config_input(config_json_or_path)
        valid, errors, steps, warnings, _ = self._validate_config_dict(config)
        payload = {
            "valid": valid,
            "config_path": resolved_path,
            "name": config.get("name", "pipeline"),
            "max_workers": config.get("max_workers", 1),
            "on_error": config.get("on_error", "skip"),
            "steps": steps,
            "errors": errors,
            "warnings": warnings,
        }
        return json.dumps(payload, indent=2, default=str)

    @_tool(
        description="Build a validated GeoAI pipeline configuration and optionally save it inside the workspace"
    )
    def build_pipeline_config(
        self,
        steps: List[Dict[str, Any]],
        name: str = "workflow_pipeline",
        max_workers: int = 1,
        output_path: Optional[str] = None,
    ) -> str:
        """Construct and validate a pipeline configuration dictionary.

        Args:
            steps: Ordered list of step dicts (each containing ``type`` and step args).
            name: Pipeline name.
            max_workers: Number of parallel worker threads.
            output_path: Optional file path inside ``workspace_dir`` to write the config.

        Returns:
            JSON string containing the validated configuration and optional saved path.
        """
        config: Dict[str, Any] = {
            "name": name,
            "max_workers": max_workers,
            "executor_type": "thread",
            "on_error": "skip",
            "steps": list(steps),
        }
        valid, errors, _, warnings, _ = self._validate_config_dict(config)
        if not valid:
            return json.dumps(
                {
                    "valid": False,
                    "errors": errors,
                    "warnings": warnings,
                    "config": config,
                },
                indent=2,
                default=str,
            )

        saved_path: Optional[str] = None
        if output_path is not None:
            resolved_out = self._resolve_and_validate_path(output_path)
            ext = os.path.splitext(resolved_out)[1].lower()
            if ext not in (".json", ".yaml", ".yml"):
                raise ValueError(
                    f"Unsupported config format '{ext}'. Use .json, .yaml, or .yml."
                )
            parent = os.path.dirname(resolved_out)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(resolved_out, "w", encoding="utf-8") as fh:
                if ext in (".yaml", ".yml"):
                    try:
                        import yaml
                    except ImportError as exc:
                        raise ImportError(
                            "PyYAML is required to write YAML pipeline configs."
                        ) from exc
                    yaml.safe_dump(config, fh, sort_keys=False)
                else:
                    json.dump(config, fh, indent=2)
            saved_path = resolved_out

        return json.dumps(
            {
                "valid": True,
                "saved_path": saved_path,
                "warnings": warnings,
                "config": config,
            },
            indent=2,
            default=str,
        )

    @_tool(
        description="Validate and run (or dry-run) a GeoAI pipeline within the sandboxed workspace"
    )
    def run_pipeline(
        self,
        config_json_or_path: str,
        input_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        dry_run: bool = True,
    ) -> str:
        """Execute or dry-run a pipeline configuration within ``workspace_dir``.

        Args:
            config_json_or_path: Inline JSON config string or path to a JSON/YAML
                config file inside ``workspace_dir``.
            input_dir: Optional input directory inside ``workspace_dir``.
            output_dir: Optional output directory inside ``workspace_dir``.
                Defaults to the directory of each input file.
            dry_run: When True (default), validates and plans execution without
                loading models or running inference.

        Returns:
            JSON string with execution summary or dry-run plan.
        """
        from ..pipeline import GlobStep

        config, resolved_config_path = self._parse_config_input(config_json_or_path)
        valid, errors, _, warnings, pipe = self._validate_config_dict(config)
        if not valid or pipe is None:
            for err in errors:
                if "Access denied" in err:
                    raise ValueError(err)
            return json.dumps(
                {
                    "success": False,
                    "dry_run": dry_run,
                    "errors": errors,
                    "warnings": warnings,
                },
                indent=2,
            )

        resolved_input_dir: Optional[str] = None
        if input_dir is not None:
            resolved_input_dir = self._resolve_and_validate_path(input_dir)
            if not os.path.isdir(resolved_input_dir):
                return json.dumps(
                    {
                        "success": False,
                        "dry_run": dry_run,
                        "error": f"Input directory not found: {input_dir}",
                    },
                    indent=2,
                )

        resolved_output_dir: Optional[str] = None
        if output_dir is not None:
            resolved_output_dir = self._resolve_and_validate_path(output_dir)

        validated_items: Optional[List[Dict[str, Any]]] = None
        if resolved_input_dir is not None:
            glob_steps = [s for s in pipe.steps if isinstance(s, GlobStep)]
            glob_step = glob_steps[0] if glob_steps else GlobStep()
            base_item: Dict[str, Any] = {"input_dir": resolved_input_dir}
            if resolved_output_dir is not None:
                base_item["output_dir"] = resolved_output_dir
            validated_items = []
            for item in glob_step.expand(base_item):
                # Validate each resolved target so symlinks cannot escape allowed roots.
                item["input_path"] = self._resolve_and_validate_input(
                    item["input_path"]
                )
                # Some steps fall back to the process working directory, which
                # may be outside the workspace, so always set an output_dir.
                item.setdefault("output_dir", os.path.dirname(item["input_path"]))
                validated_items.append(item)

        output_dirs_to_check: List[str] = []
        if resolved_output_dir is not None:
            output_dirs_to_check.append(resolved_output_dir)
        elif resolved_input_dir is not None:
            output_dirs_to_check.append(resolved_input_dir)
            if validated_items:
                for item in validated_items:
                    parent = os.path.dirname(item["input_path"])
                    if parent and parent not in output_dirs_to_check:
                        output_dirs_to_check.append(parent)

        for step in pipe.steps:
            out_name = getattr(step, "output_filename", None)
            if isinstance(out_name, str):
                for target_dir in output_dirs_to_check:
                    self._resolve_and_validate_path(os.path.join(target_dir, out_name))

        if dry_run:
            return json.dumps(
                {
                    "success": True,
                    "dry_run": True,
                    "name": pipe.name,
                    "config_path": resolved_config_path,
                    "input_dir": resolved_input_dir,
                    "output_dir": resolved_output_dir,
                    "max_workers": pipe.max_workers,
                    "steps": [
                        {"type": s.__class__.__name__, "name": s.name}
                        for s in pipe.steps
                    ],
                    "matched_count": (
                        len(validated_items) if validated_items is not None else None
                    ),
                    "warnings": warnings,
                },
                indent=2,
            )

        if resolved_input_dir is None:
            return json.dumps(
                {
                    "success": False,
                    "dry_run": False,
                    "error": "input_dir is required when dry_run=False.",
                },
                indent=2,
            )

        protected = frozenset(
            os.path.normcase(item["input_path"]) for item in validated_items or []
        )
        for step in pipe.steps:
            step._protected_inputs = protected

        result = pipe.run(
            items=validated_items or [],
            output_dir=resolved_output_dir,
        )
        return json.dumps(
            {
                "success": len(result.failed) == 0,
                "dry_run": False,
                "name": pipe.name,
                "summary": result.summary,
                "checkpoint_path": result.checkpoint_path,
                "failed_items": [
                    {"input_path": item.get("input_path"), "error": err}
                    for item, err in result.failed
                ],
                "warnings": warnings,
            },
            indent=2,
            default=str,
        )
