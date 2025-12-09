import logging
import uuid
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

# torchaudio >= 2.9 dropped the top-level AudioMetaData symbol. Older pyannote/whisperx code
# still imports torchaudio.AudioMetaData directly, so we provide a shim before those imports run.
try:
    import torchaudio

    if not hasattr(torchaudio, "AudioMetaData"):
        # Define a minimal compatible container used by torchaudio.info callers.
        class AudioMetaData:
            def __init__(self, sample_rate, num_channels, num_frames, bits_per_sample=None, encoding=None):
                self.sample_rate = sample_rate
                self.num_channels = num_channels
                self.num_frames = num_frames
                self.bits_per_sample = bits_per_sample
                self.encoding = encoding

        torchaudio.AudioMetaData = AudioMetaData

    # Ensure torchaudio.info exists and returns AudioMetaData.
    if not hasattr(torchaudio, "info") and hasattr(torchaudio, "io") and hasattr(torchaudio.io, "info"):
        torchaudio.info = torchaudio.io.info

    # Ensure torchaudio.list_audio_backends exists (removed in 2.9 CPU-only builds).
    if not hasattr(torchaudio, "list_audio_backends"):
        def _list_audio_backends():
            return ["soundfile"]
        torchaudio.list_audio_backends = _list_audio_backends

    # Allowlist OmegaConf types for torch.load when weights_only=True (PyTorch 2.6+ default).
    try:
        import torch
        import builtins
        import typing as _typing
        import collections
        from torch.serialization import add_safe_globals
        from torch.torch_version import TorchVersion
        from omegaconf import listconfig, dictconfig, base as omegabase, nodes as omeganodes

        try:
            from pyannote.audio.core.model import Introspection
        except Exception:
            Introspection = None

        try:
            from pyannote.audio.core.task import Specifications
        except Exception:
            Specifications = None

        try:
            from pyannote.audio.core.task import Problem
        except Exception:
            Problem = None

        try:
            from pyannote.audio.core.task import Resolution
        except Exception:
            Resolution = None

        add_safe_globals(
            [
                listconfig.ListConfig,
                dictconfig.DictConfig,
                omegabase.ContainerMetadata,
                omegabase.Metadata,
                omeganodes.AnyNode,
                _typing.Any,
                builtins.list,
                builtins.dict,
                builtins.set,
                builtins.tuple,
                builtins.str,
                builtins.int,
                builtins.float,
                builtins.bool,
                type(None),
                collections.defaultdict,
                TorchVersion,
                Introspection,
                Specifications,
                Problem,
                Resolution,
            ]
        )
    except Exception:
        pass
except Exception:
    # If torchaudio import fails, let the downstream import raise the real error.
    pass

from whisperx_api_server.dependencies import ApiKeyDependency, get_config

from whisperx_api_server.logger import setup_logger

from whisperx_api_server.models import (
    load_model_instance,
    load_align_model_cached,
    load_diarize_model_cached
)

from whisperx_api_server.routers.misc import (
    router as misc_router,
)

from whisperx_api_server.routers.models import (
    router as models_router,
)

from whisperx_api_server.routers.transcriptions import (
    router as transcribe_router,
)

class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()
    logger = logging.getLogger(__name__)

    if config.whisper.preload_model is not None:
        logger.info(f"Loading model {config.whisper.preload_model}")
        await load_model_instance(config.whisper.preload_model)

    if config.alignment.preload_model is not None:
        logger.info(f"Loading model {config.alignment.preload_model}")
        await load_align_model_cached(config.alignment.preload_model)

    if config.diarization.preload_model is not None:
        logger.info(f"Loading model {config.diarization.preload_model}")
        await load_diarize_model_cached(config.diarization.preload_model)

    yield

def create_app() -> FastAPI:
    config = get_config()
    setup_logger(config.log_level)
    logger = logging.getLogger(__name__)

    logger.debug(f"Config: {config}")

    dependencies = []
    if config.api_key is not None or config.api_keys_file is not None:
        dependencies.append(ApiKeyDependency)

    app = FastAPI(lifespan=lifespan)

    # Misc router is for not protected endpoints like healthcheck
    app.include_router(misc_router)
    
    app.include_router(models_router, dependencies=dependencies)
    app.include_router(transcribe_router, dependencies=dependencies)

    if config.allow_origins is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.allow_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    app.add_middleware(RequestIDMiddleware)

    return app

app = create_app()
