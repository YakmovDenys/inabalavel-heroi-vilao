from .core.attachments import (
    AttachmentProcessingConfig,
    AttachmentTextProcessor,
    extract_attachment_text,
)
from .backends import (
    BackendTextCompletionPort,
    ChatMessage,
    ClaudeCLIBackend,
    CompletionRequest,
    CompletionResult,
    CodexCLIBackend,
    GeminiCLIBackend,
    ModelBackend,
    OpenCodeBackend,
    OpenCodeCLIBackend,
    OllamaBackend,
    build_backend,
    build_text_completion_port,
)
from .completion_phase import (
    PHASE_NARRATION,
    PHASE_RESEARCH,
    current_phase,
    phase,
)
